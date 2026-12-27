import json
from zipfile import ZipFile

import pytest

from profiler import campaign_runner, scheduler
from profiler.campaign import create, validate
from profiler.campaign_cli import launch, request
from profiler.cli import main
from tt_trace.artifacts import load, save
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


def test_campaign_pause_resume_and_export_only(tmp_path, monkeypatch):
    data = cpu()
    data["workers"] = 1
    data["profiles"] += [{**data["profiles"][0], "variant": "again"}]
    folder = create(spec(tmp_path, {"id": "base", "config": data}), tmp_path, allow_dirty=True)
    starts = []

    def fake(profile, notify, cancelled, *, run, provenance, tracy):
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
    assert main([*cli, "validate", str(path), "--json"]) == 0
    assert json.loads(capsys.readouterr().out) == {"first": 1}
    assert main([*cli, "run", str(path), "--allow-dirty", "--json"]) == 0
    state = json.loads(capsys.readouterr().out)
    assert state["status"] == "completed"
    assert main([*cli, "export", state["id"]]) == 0
    folder = tmp_path / "campaigns" / state["id"]
    with ZipFile(folder / "exports/campaign.zip") as archive:
        report = json.loads(archive.read("report.json"))
        assert report["captures"][0]["numeric_pass"] and report["samples"]
        assert "samples.csv" in archive.namelist()


def test_disk_pause_and_cancel(tmp_path, monkeypatch):
    path = spec(tmp_path, {"id": "control", "config": cpu()})
    save(path, {**load(path), "min_free_gib": 10**9})
    folder = create(path, tmp_path, allow_dirty=True)
    assert launch(folder, allow_dirty=True, background=False) == 1
    assert "disk" in status(folder)["reason"]
    assert not (tmp_path / "suites").exists()
    request(folder, "cancel")
    assert status(folder)["status"] == "cancelled"


def test_waiting_for_stack_can_be_cancelled(tmp_path, monkeypatch):
    from profiler import build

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
