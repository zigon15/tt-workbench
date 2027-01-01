import csv
import json
from io import StringIO
from zipfile import ZipFile

import pytest

from profiler import build, campaign, campaign_runner, capture, jobs, scheduler
from profiler.api import resolve_job
from profiler.campaign import create, validate
from profiler.campaign_cli import launch, request
from profiler.capture import manifest
from profiler.cli import main
from tt_trace.artifacts import WORKSPACE, load, save
from tt_trace.campaigns import configuration, status, store_path


def spec(tmp_path, *stages, **options):
    path = tmp_path / "search.json"
    save(path, dict(version=1, name="Search", stages=stages, min_free_gib=0, **options))
    return path


def cpu():
    return {
        "version": 1,
        "profiles": [{"version": 1, "experiment": "tiny_mlp", "backward": "none", "steps": 1}],
    }


@pytest.mark.parametrize(
    "path", sorted((WORKSPACE / "benchmarks/presets").glob("*.json")), ids=lambda path: path.stem
)
def test_benchmark_presets_resolve_as_standalone_suites(path, tmp_path):
    job = resolve_job(load(path), tmp_path)
    assert job.suite is not None and job.profiles


def test_campaign_memory_budget_and_worker_limit(tmp_path, monkeypatch):
    profiles = resolve_job(
        load(WORKSPACE / "benchmarks/presets/resnet18-cache-peers.json"), tmp_path
    ).profiles
    p = profiles[0]
    history = tmp_path / "suites/prior"
    run = history / "models" / p.key
    run.mkdir(parents=True)
    save(history / "suite.json", {"models": {p.key: {"status": "passed", "elapsed_s": 120}}})
    save(run / "manifest.json", manifest(run, p, {}))
    monkeypatch.setattr(scheduler, "memory_budget", lambda: 30)
    assert campaign_runner.estimates(tmp_path, profiles, 6)["seconds"] == 120
    assert campaign_runner.estimates(tmp_path, profiles, 6, budget=29)["seconds"] == 240
    assert campaign_runner.estimates(tmp_path, profiles, 3)["seconds"] == 240
    assert campaign_runner.estimates(tmp_path, profiles, 1)["seconds"] == 720
    assert campaign_runner.estimates(tmp_path, profiles, 6, budget=4)["seconds"] == 720
    # Historical timings must not be used for the current compiler.
    save(run / "manifest.json", {**manifest(run, p, {}), "stack": "reference"})
    assert campaign_runner.estimates(tmp_path, profiles, 6)["seconds"] is None


def test_estimate_fills_spare_capacity_and_respects_exclusive_training(tmp_path):
    from profiler.config import resolve

    def profile(key, **options):
        return resolve(
            tmp_path,
            {
                "experiment": "resnet18",
                "variant": key,
                "backend": "ttsim",
                "noc": True,
                "backward": "none",
                **options,
            },
        )

    small = profile("small", conv_multiply_fusion=True)
    large = profile("large", size=224)
    slow = profile("device", size=224, const_eval_cpu=False)
    train = profile("training", backward="native")
    profiles = [small, large, slow, train]
    times = {small.key: 8, large.key: 4, slow.key: 10, train.key: 3}
    # 22 + 5 fit. The 9 GiB control waits for device constants to finish.
    assert scheduler.estimate_seconds(profiles, 3, 30, times) == 17
    assert scheduler.estimate_seconds(profiles, 3, 36, times) == 13
    assert campaign_runner.estimates(tmp_path, profiles, 3)["seconds"] is None


def test_campaign_freezes_presets_and_rejects_drift(tmp_path):
    save(tmp_path / "cpu.json", cpu())
    path = spec(tmp_path, {"id": "control", "config": "cpu.json"})
    folder = create(path, tmp_path, allow_dirty=True)
    state = status(folder)
    assert state["status"] == "queued"
    save(tmp_path / "cpu.json", {})
    assert configuration(folder, state)["stages"][0]["config"]["profiles"][0]["steps"] == 1
    save(folder / "configuration.json", {})
    with pytest.raises(ValueError, match="changed"):
        configuration(folder, state)
    with pytest.raises(ValueError):
        store_path(tmp_path, "campaigns", "../test")


def test_campaign_validate_dependencies(tmp_path):
    first = {"id": "base", "config": cpu()}
    for stage in [
        first,
        {"id": "b", "confirm": "base"},
        {"id": "b", "from": "future"},
        {"id": "../a", "config": cpu()},
        {"id": "b", "shell": "ls"},
    ]:
        with pytest.raises(ValueError):
            validate(spec(tmp_path, first, stage), tmp_path)
    first["config"]["profiles"][0].update(backend="ttsim", experiment="resnet18")
    first.update(screen=True, sweeps=["baseline"])
    _, stages = validate(
        spec(
            tmp_path,
            first,
            {"id": "full", "confirm": "base"},
            {"id": "reuse", "from": "full", "variant": "default--native", "workers": 1},
        ),
        tmp_path,
    )
    assert len(stages["base"]["profiles"]) == 8
    assert stages["full"]["profiles"][0]["noc"]
    assert stages["reuse"]["workers"] == 1


def test_search_previews_and_selection(tmp_path, monkeypatch):
    config = WORKSPACE / "benchmarks/campaigns/resnet18-campaign.json"
    _, preview = validate(config, tmp_path)
    assert len(preview["spatial-full"]["profiles"]) == 4
    assert len(preview["input-full"]["profiles"]) == 2
    assert [
        len(preview[key]["profiles"]) for key in ("stock", "stock-full", "input", "spatial")
    ] == [24, 12, 2, 6]
    # Exercise the coordinator with simulated suite outcomes only.
    monkeypatch.setattr(build, "BUILD_RECORD", tmp_path / "test-stack.json")
    base = cpu()
    base["profiles"][0].update(backend="ttsim", experiment="resnet18")
    path = spec(
        tmp_path,
        {"id": "stock", "config": base, "sweeps": ["baseline"], "screen": True},
        {"id": "full", "confirm": "stock"},
        {"id": "level2", "from": "full", "where": {"optimization_level": 2}, "workers": 1},
    )
    repos = {"workbench": {"dirty": False}, "tt-xla": {"dirty": False}}
    for module in (campaign, campaign_runner, jobs):
        monkeypatch.setattr(module, "inspect_sources", lambda *a, **k: (repos, {}))
    monkeypatch.setattr(
        jobs, "prepare_stack", lambda *_: ({"build_id": "test", "runtime": "mock"}, None)
    )

    def simulate(profile, notify, cancelled, *, run, provenance, tracy, pause=None):
        meta = manifest(run, profile, provenance)
        span = {"default--native-o1": 10, "default--native": 20}.get(profile.variant, 100)
        if not profile.noc and profile.variant == "default--native":
            span = 5
        stats = {"steps": profile.steps, "covered": profile.steps, "median": span}
        meta.update(
            status="completed",
            model_sha256="model",
            fixture_sha256="fixture",
            numeric_pass=True,
            fallbacks=[],
            benchmark={"summary": {"step": {"span_cycles": stats}}},
        )
        save(run / "manifest.json", meta)
        return 0

    monkeypatch.setattr(scheduler, "capture", simulate)
    folder = create(path, tmp_path)
    monkeypatch.setattr(scheduler, "memory_budget", lambda: 30)
    assert launch(folder, background=False) == 0
    result = status(folder)
    assert result["stages"][0]["estimate"]["memory_budget_gib"] == 30
    assert result["stages"][0]["estimate"]["as_of"] >= result["stages"][0]["started_at"]
    assert result["stages"][1]["winners"][0].endswith("--native-o1")
    promoted = next(
        row for row in result["stages"][1]["shortlist"] if row["key"].endswith("--native-o1")
    )
    assert (promoted["screen_rank"], promoted["full_rank"]) == (2, 1)
    assert result["stages"][2]["selected"][0].endswith("--native")
    assert load(folder / "presets/level2.json")["workers"] == 1


def test_campaign_pause_resume_and_export_only(tmp_path, monkeypatch):
    data = cpu()
    data["workers"] = 1
    data["profiles"] += [{**data["profiles"][0], "variant": "again"}]
    folder = create(spec(tmp_path, {"id": "base", "config": data}), tmp_path, allow_dirty=True)
    starts = []

    def fake(profile, notify, cancelled, *, run, provenance, tracy, pause=None):
        starts.append(profile.key)
        if len(starts) == 1:
            request(folder, "pause")
        save(
            run / "manifest.json",
            {
                "status": "completed",
                "experiment": profile.experiment,
                "variant": profile.variant,
                "provenance": provenance,
                "numeric_pass": True,
            },
        )
        return 0

    monkeypatch.setattr(scheduler, "capture", fake)

    def run():
        return launch(folder, allow_dirty=True, background=False)

    assert run() == 1 and status(folder)["status"] == "paused"
    assert starts == ["tiny_mlp"]
    with monkeypatch.context() as m:

        def failed(*args):
            raise OSError("export failed")

        m.setattr(campaign_runner, "export", failed)
        assert run() == 1 and status(folder)["reason"] == "export failed"
    assert run() == 0
    assert starts == ["tiny_mlp", "tiny_mlp--again"]
    assert status(folder)["status"] == "completed"
    assert len(list(tmp_path.glob("suites/*"))) == 1
    assert (folder / "exports/base.zip").exists()
    with pytest.raises(ValueError, match="unfinished"):
        run()


def test_cpu_campaign_cli(tmp_path, capsys):
    path = spec(tmp_path, {"id": "first", "config": cpu()})
    cli = ["--output", str(tmp_path), "campaign"]
    assert main([*cli, "validate", str(path), "--local", "--json"]) == 0
    assert json.loads(capsys.readouterr().out) == {"first": 1}
    assert main([*cli, "run", str(path), "--local", "--allow-dirty", "--json"]) == 0
    state = json.loads(capsys.readouterr().out)
    assert state["status"] == "completed"
    assert main([*cli, "export", state["id"]]) == 0
    folder = tmp_path / "campaigns" / state["id"]
    with ZipFile(folder / "exports/campaign.zip") as archive:
        report = json.loads(archive.read("report.json"))
        assert report["captures"][0]["numeric_pass"] and report["samples"]
        metrics = report["compilation"][0]
        assert metrics["capture_s"] >= metrics["fixtures_s"] > 0
        assert metrics["measured_s"] > 0 and "jit_hits" not in metrics
        assert metrics["reservation_gib"] == 1 and metrics["memory_budget_gib"] >= 1
        assert metrics["peak_host_rss_bytes"] > 0
        assert "compilation.csv" in archive.namelist()
        assert "samples.csv" in archive.namelist()


def test_adaptive_eta_tracks_active_elapsed_and_concurrency(tmp_path):
    runner = campaign_runner.Runner(tmp_path / "campaigns" / "test")
    data = cpu()
    data["profiles"] += [{**data["profiles"][0], "variant": str(i)} for i in range(2)]
    runner.profiles = resolve_job(data).profiles
    runner.durations = {p.key: 60 for p in runner.profiles}
    estimate = {"memory_budget_gib": 8}
    runner.stage = {
        "models": {p.key: {"status": "queued"} for p in runner.profiles},
        "estimate": estimate,
    }
    runner.update_eta({"running": {}, "peak_workers": 0})
    assert estimate["seconds"] is None
    runner.stage["models"]["tiny_mlp"]["status"] = "running"
    runner.update_eta({"running": {"tiny_mlp": 20}, "peak_workers": 1})
    assert estimate["seconds"] == 160
    runner.stage["models"]["tiny_mlp--0"]["status"] = "running"
    runner.update_eta({"running": {"tiny_mlp": 20, "tiny_mlp--0": 0}, "peak_workers": 2})
    assert estimate["seconds"] == 100
    runner.update_eta({"running": {"tiny_mlp": 61, "tiny_mlp--0": 41}, "peak_workers": 2})
    assert estimate["seconds"] is None


def test_adaptive_campaign_exports_decisions(tmp_path, monkeypatch):
    from profiler import resources

    monkeypatch.setattr(
        resources, "sample", lambda: resources.Sample(32 * 2**30, 24 * 2**30, 0, False, (100, 50))
    )
    data = cpu()
    data["profiles"] += [{**data["profiles"][0], "variant": "again"}]
    path = spec(tmp_path, {"id": "base", "config": data}, adaptive_workers=True, workers=2)
    folder = create(path, tmp_path, allow_dirty=True)

    def fake(profile, notify, cancelled, *, run, provenance, tracy, pause=None):
        assert provenance["adaptive_workers"] and provenance["ram_target"] == 80
        save(
            run / "manifest.json",
            {**manifest(run, profile, provenance), "status": "completed", "numeric_pass": True},
        )
        return 0

    monkeypatch.setattr(scheduler, "capture", fake)
    assert launch(folder, background=False, allow_dirty=True) == 0
    stage = status(folder)["stages"][0]
    assert stage["resources"]["peak_workers"] == 2
    assert stage["resources"]["active"] == 0
    with ZipFile(folder / "exports/base.zip") as archive:
        rows = json.loads(archive.read("report.json"))["resources"]
        csv_rows = list(csv.DictReader(StringIO(archive.read("resources.csv").decode())))
    assert len(rows) == len(csv_rows) >= 2
    assert (
        rows[0]["started"] == json.loads(csv_rows[0]["started"]) == ["tiny_mlp", "tiny_mlp--again"]
    )
    assert rows[0]["available_bytes"] == int(csv_rows[0]["available_bytes"]) == 24 * 2**30
    assert rows[-1]["reason"] == csv_rows[-1]["reason"] == "Queue drained"
    saved = load(tmp_path / "suites" / stage["suite"] / "configuration.json")
    assert saved["adaptive_workers"] and saved["workers"] == 2


def test_disk_pause_and_cancel(tmp_path, monkeypatch):
    path = spec(tmp_path, {"id": "control", "config": cpu()})
    save(path, {**load(path), "min_free_gib": 10**9})
    folder = create(path, tmp_path, allow_dirty=True)
    assert launch(folder, allow_dirty=True, background=False) == 1
    assert "disk" in status(folder)["reason"]
    assert not (tmp_path / "suites").exists()
    request(folder, "cancel")
    assert status(folder)["status"] == "cancelled"


def test_patched_build_disk_warning_reports_configured_threshold(tmp_path, monkeypatch):
    runner = campaign_runner.Runner(tmp_path / "campaigns" / "example")
    runner.state = {"status": "running", "sources": {}}
    runner.spec = {"min_free_gib": 24, "build_free_gib": 40}
    runner.stage = {"patch": "test"}
    usage = campaign_runner.shutil.disk_usage(tmp_path)._replace(free=30 * 2**30)
    monkeypatch.setattr(campaign_runner.shutil, "disk_usage", lambda _: usage)
    with pytest.raises(campaign_runner.Paused, match="patched build.*40 GiB free"):
        runner.before_start({})


def test_waiting_for_stack_can_be_cancelled(tmp_path, monkeypatch):
    monkeypatch.setattr(build, "BUILD_RECORD", tmp_path / "build.json")

    def cancel():
        raise KeyboardInterrupt

    with build.build_lock(True), pytest.raises(KeyboardInterrupt), build.build_lock(True, cancel):
        pytest.fail("lock should still be held")


def test_crash_recovery_preserves_complete_manifest(tmp_path):
    folder = tmp_path / "suites" / "test"
    state = {"status": "running", "models": {}}
    for key, status_value in (("done", "completed"), ("partial", "running")):
        path = folder / "models" / key
        path.mkdir(parents=True)
        save(path / "manifest.json", {"status": status_value, "numeric_pass": True})
        state["models"][key] = {"status": "running"}
    save(folder / "suite.json", state)
    jobs = campaign_runner.recover(folder, {})["models"]
    assert jobs["done"]["status"] == "passed" and jobs["partial"]["status"] == "cancelled"


def test_resume_verified_report_without_repeating_worker(tmp_path, monkeypatch):
    data = cpu()
    data["profiles"][0]["backward"] = "native"
    folder = create(spec(tmp_path, {"id": "training", "config": data}), tmp_path, allow_dirty=True)
    publish = capture.publish_report

    def interrupt(run, notify, cancelled):
        request(folder, "pause")
        assert cancelled()
        raise KeyboardInterrupt

    monkeypatch.setattr(capture, "publish_report", interrupt)
    assert launch(folder, allow_dirty=True, background=False) == 1
    state = status(folder)
    assert state["status"] == "paused"
    suite = tmp_path / "suites" / state["stages"][0]["suite"]
    run = suite / "models/tiny_mlp"
    meta = load(run / "manifest.json")
    assert meta["stage"] == "report" and meta["execution_sha256"]
    assert load(suite / "suite.json")["models"]["tiny_mlp"]["report_pending"]
    monkeypatch.setattr(capture, "publish_report", publish)
    monkeypatch.setattr(capture, "execute", lambda *a: pytest.fail("repeated worker"))
    tensor = run / "tensors/0_backward.pt"
    original = tensor.read_bytes()
    tensor.write_bytes(b"corrupt")
    assert launch(folder, allow_dirty=True, background=False) == 1
    assert "Report inputs changed" in status(folder)["reason"]
    tensor.write_bytes(original)
    assert launch(folder, allow_dirty=True, background=False) == 0
    assert status(folder)["stages"][0]["counts"] == {"passed": 1}
    result = load(run / "manifest.json")
    assert result["status"] == "completed" and result["numeric_pass"]
    assert "execution_sha256" not in result and "cancelled" not in result
    assert result["run_id"] == meta["run_id"]
    assert result["compilation"]["report_recovered"]
    assert result["compilation"]["execution_s"] == meta["compilation"]["execution_s"]
    assert result["training_quality"] == "pass"
    assert not (suite / "reruns").exists()
