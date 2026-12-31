import csv
import json
import threading
from io import StringIO
from zipfile import ZipFile

import pytest

from profiler import campaign, campaign_runner, jobs, scheduler, tiers
from profiler.campaign_cli import launch
from profiler.capture import manifest
from profiler.cli import main
from profiler.tier_report import report, summary
from tt_experiments import MODELS, benchmark_names
from tt_trace.artifacts import WORKSPACE, load, save
from tt_trace.campaigns import benchmark_frontend, status


@pytest.mark.parametrize("frontend", ["xla", "crank"])
def test_model_correctness_coverage(tmp_path, frontend):
    path = WORKSPACE / f"benchmarks/campaigns/model-correctness-{frontend}.json"
    spec, suites = campaign.validate(path, tmp_path)
    levels = range(3) if frontend == "xla" else [0]
    expected = {
        (level, name, MODELS[name].sizes[0], mode)
        for level in levels
        for name in benchmark_names()
        for mode in ("none", "native")
    }
    if frontend == "xla":
        # Reuse the combined reader suite and the existing 32px training check.
        expected -= {(2, "simple_transformer", 64, "native"), (2, "vit", 32, "native")}
        expected.add((1, "resnet18", 32, "none"))
        expected.update((1, "resnet18", 224, mode) for mode in ("none", "native"))
        assert spec["overlap"]["workers"] == 4
    for suite in suites.values():
        assert not suite["fail_fast"] and not suite["performance_patches"]
        for p in suite["profiles"]:
            assert p["frontend"] == frontend and p["stack"] == "aligned"
            assert p["execution"] == "compiled" and p["precision"] == "bfloat16"
            assert (p["steps"], p["warmup"], p["seed"]) == (1, 0, 7)
            assert not p["device_timing"] and not p["noc"]
            if frontend == "xla":
                assert p["tt_mode"] == "default" and p["math_fidelity"] == "hifi4" and p["fp32_acc"]
            else:
                assert suite["workers"] == 1 and "optimization_level" not in p
            expected.remove(
                (p.get("optimization_level", 0), p["experiment"], p["size"], p["backward"])
            )
    assert not expected


def test_focus_training_level_campaign(tmp_path):
    _, suites = campaign.validate(
        WORKSPACE / "benchmarks/campaigns/focus-training-levels.json", tmp_path
    )
    assert list(suites) == ["level-0", "level-1", "level-2"]
    reference = suites["level-0"]["profiles"]
    assert len(reference) == 3
    for profile in reference:
        assert profile["tt_mode"] == "default" and profile["backward"] == "native"
        assert profile["precision"] == "bfloat16" and profile["math_fidelity"] == "hifi4"
        assert profile["fp32_acc"] and profile["device_timing"] and not profile["noc"]
        assert (profile["warmup"], profile["steps"]) == (1, 3)
    for level, suite in enumerate(suites.values()):
        assert not suite["performance_patches"] and suite["workers"] == 3
        assert suite["profiles"] == [{**p, "optimization_level": level} for p in reference]


def test_shared_xla_verification(tmp_path):
    _, suites = campaign.validate(
        WORKSPACE / "benchmarks/campaigns/focus-xla-verification.json", tmp_path
    )
    assert len(suites) == 6
    base = suites["train-0"]["profiles"]
    assert len(base) == 3
    assert all(p["tt_mode"] == "default" and p["noc"] and p["steps"] == 3 for p in base)
    for prefix, backward in (("train", "native"), ("infer", "none")):
        for name, level in (("0", 0), ("1", 1), ("device", 1)):
            suite = suites[f"{prefix}-{name}"]
            assert suite["workers"] == 1 and not suite["performance_patches"]
            change = {"const_eval_inputs_to_system_memory": False} if name == "device" else {}
            assert suite["profiles"] == [
                {**p, "backward": backward, "optimization_level": level, **change} for p in base
            ]


@pytest.mark.parametrize("tier", tiers.TIERS)
@pytest.mark.parametrize("stack", ["reference", "aligned"])
@pytest.mark.parametrize("tt_mode", ["default", "metadata"])
def test_uniform_xla_settings(tmp_path, tier, stack, tt_mode):
    _, suites = tiers.plan(
        tmp_path,
        tier,
        mode="both",
        stack=stack,
        tt_mode=tt_mode,
        settings={"optimization_level": 0},
    )
    for phase in ("inference", "backward"):
        control = suites[f"xla-{phase}-control"]["profiles"]
        candidate = suites[f"xla-{phase}"]["profiles"]
        assert all(p["optimization_level"] == 1 for p in control)
        assert all(p["math_fidelity"] == "hifi4" and p["fp32_acc"] for p in control)
        assert candidate == [{**p, "optimization_level": 0} for p in control]
        if tier == "full":
            assert all("optimization_level" not in p for p in suites[f"crank-{phase}"]["profiles"])


def test_training_tiers_and_modes(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(scheduler, "memory_budget", lambda: 30)

    def validate(*args):
        assert (
            main(["benchmark", "validate", "--local", *args, "--output", str(tmp_path), "--json"])
            == 0
        )
        return json.loads(capsys.readouterr().out)

    result = validate()
    assert result["tier"] == "focus"
    assert result["captures"] == 3
    assert result["seconds"] is None
    (focus,) = result["stages"]
    assert {p["tt_mode"] for p in focus["profiles"]} == {"default"}
    assert "Performance (default)" in tiers.describe(result)
    diagnostics = validate("--tt-mode", "metadata", "--no-fx-fusion")
    assert diagnostics["captures"] == 6
    assert {p["tt_mode"] for s in diagnostics["stages"] for p in s["profiles"]} == {"metadata"}
    assert "Diagnostics (metadata)" in tiers.describe(diagnostics)
    assert focus["workers"] == 3
    assert not any(p["exclusive"] for p in focus["profiles"])
    tune = validate("tune")
    assert tune["captures"] == 6
    (training,) = tune["stages"]
    assert training["workers"] == 5
    profiles = training["profiles"]
    assert profiles[:3] == focus["profiles"]
    assert [(p["experiment"], p["size"]) for p in profiles] == [
        ("tiny_mlp", 128),
        ("residual_cnn", 16),
        ("simple_transformer", 64),
        ("encoder_decoder_cnn", 32),
        ("vit", 32),
        ("resnet18", 64),
    ]
    assert [p["experiment"] for p in profiles if p["exclusive"]] == ["resnet18"]
    assert profiles[-1]["reservation_gib"] == tune["memory_budget_gib"]
    for p in profiles:
        assert p["frontend"] == "xla" and p["reservation_gib"] > 0
        assert p["backward"] == "native" and p["precision"] == "bfloat16"
        assert p["warmup"] == p["steps"] == 1 and p["device_timing"] and not p["noc"]
    for tier, count in (("focus", 3), ("tune", 6)):
        inference = validate(tier, "--inference-only")
        assert inference["captures"] == count
        assert all(p["backward"] == "none" for p in inference["stages"][0]["profiles"])
        assert validate(tier, "--include-inference")["captures"] == 2 * count
    assert validate("--backward-only")["captures"] == 3
    for flag in ("--backward-only", "--inference-only"):
        assert (
            main(["--output", str(tmp_path), "benchmark", "validate", "--local", "full", flag]) == 1
        )
        assert "Full always runs inference and native training" in capsys.readouterr().err
    full = validate("full")
    assert full["captures"] == 32 and full["frontend"] == "both"
    assert validate("full", "--frontend", "both")["stages"] == full["stages"]
    for frontend in ("xla", "crank"):
        selected = validate("full", "--frontend", frontend)
        assert selected["frontend"] == frontend and selected["captures"] == 16
        assert selected["stages"] == [s for s in full["stages"] if s["id"].startswith(frontend)]
    assert not list(tmp_path.iterdir())


def test_full_single_frontend_options(tmp_path, capsys):
    args = ["--output", str(tmp_path), "benchmark", "validate", "--local", "full"]
    xla = ["--frontend", "xla", "--patch", "compiler-controls", "--optimization-level", "2"]
    assert main([*args, *xla, "--json"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["captures"] == 32 and "Crank" not in tiers.describe(result)
    for control, patched in zip(result["stages"][:2], result["stages"][2:], strict=True):
        assert control["profiles"] == patched["profiles"]
        assert control["patches"] == [] and patched["patches"] == ["compiler-controls"]
    assert main(["--output", str(tmp_path), "benchmark", "run", "--local", "full", *xla]) == 1
    assert "--approve-full" in capsys.readouterr().err
    assert main([*args, "--frontend", "crank", "--crank-execution", "regional", "--json"]) == 0
    crank = json.loads(capsys.readouterr().out)
    assert crank["captures"] == 16 and "XLA" not in tiers.describe(crank)
    for stage in crank["stages"]:
        assert stage["workers"] == 1 and all(
            p["execution"] == "regional" for p in stage["profiles"]
        )
    assert not list(tmp_path.iterdir())


def test_full_crank_level_is_independent(tmp_path, capsys):
    args = [
        "--output",
        str(tmp_path),
        "benchmark",
        "validate",
        "--local",
        "full",
        "--crank-execution",
        "compiled",
        "--crank-optimization-level",
        "2",
        "--json",
    ]
    assert main(args) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["captures"] == 32
    for stage in result["stages"]:
        for p in stage["profiles"]:
            assert p["optimization_level"] == (2 if p["frontend"] == "crank" else 1)


def test_crank_level_report(simulator):
    baseline = simulator(frontend="crank", crank_execution="compiled")
    selected = simulator(frontend="crank", crank_execution="compiled", crank_optimization_level=2)
    result = report(selected, baseline.name)
    for row in result["comparisons"]:
        assert (row["baseline_optimization_level"], row["optimization_level"]) == (0, 2)
    assert "compiled · O0 → O2" in summary(result)


@pytest.mark.parametrize(
    "args",
    [
        ["focus", "--frontend", "both"],
        ["tune", "--frontend", "crank"],
        ["full", "--frontend", "xla", "--crank-execution", "compiled"],
        ["full", "--frontend", "xla", "--crank-optimization-level", "2"],
        ["full", "--frontend", "crank", "--crank-optimization-level", "1"],
        ["full", "--frontend", "crank", "--patch", "compiler-controls"],
        ["full", "--frontend", "crank", "--optimization-level", "1"],
        ["full", "--frontend", "crank", "--stack", "reference"],
        ["full", "--frontend", "crank", "--tt-mode", "default"],
        ["full", "--frontend", "crank", "--workers", "3"],
    ],
)
def test_incompatible_frontend_options(tmp_path, args, capsys):
    assert main(["--output", str(tmp_path), "benchmark", "validate", "--local", *args]) == 1
    assert "TT-" in capsys.readouterr().err


def test_search_preserves_native_backward(tmp_path):
    spec, suites = tiers.plan(tmp_path, mode="both", sweep="baseline")
    assert [len(s["profiles"]) for s in suites.values()] == [24, 3, 12]
    assert [s.get("screen") for s in spec["stages"]] == [True, False, None]
    assert all(p["backward"] == "native" for p in suites["xla-backward"]["profiles"])
    assert len(tiers.plan(tmp_path, mode="both", sweep="baseline", confirm=False)[1]) == 2
    with pytest.raises(ValueError, match="image-only"):
        tiers.plan(tmp_path, mode="inference", sweep="input")
    _, tuned = tiers.plan(tmp_path, mode="both", sweep="tuning", patches=["compiler-controls"])
    for name, data in tuned.items():
        expected = 2 if "inference" in name else 1
        assert all(p["optimization_level"] == expected for p in data["profiles"])
    with pytest.raises(ValueError, match="--inference-only"):
        tiers.plan(tmp_path, sweep="baseline")
    with pytest.raises(ValueError, match="require inference"):
        tiers.plan(tmp_path, mode="backward", sweep="stock")
    with pytest.raises(ValueError, match="fixed configurations"):
        tiers.plan(tmp_path, "full", sweep="baseline")


def test_full_scheduling_and_approval(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(scheduler, "memory_budget", lambda: 37)
    spec, suites = tiers.plan(tmp_path, "full", patches=["compiler-controls"])
    preview = tiers.preview(tmp_path, spec, suites)
    assert preview["xla_only"] and preview["captures"] == 48
    for stage in preview["stages"]:
        crank = stage["id"].startswith("crank")
        assert stage["workers"] == (1 if crank else 6)
        if crank:
            assert not stage["patches"]
        profiles = stage["profiles"]
        assert [p["experiment"] for p in profiles] == benchmark_names()
        for p in profiles:
            assert p["size"] == MODELS[p["experiment"]].sizes[0]
            assert p["device_timing"] and not p["noc"]
            assert (p["warmup"], p["steps"]) == (0, 1)
            exclusive = p["backward"] == "native" and p["experiment"] in ("resnet18", "alexnet")
            assert p["exclusive"] == exclusive
            if exclusive:
                assert p["reservation_gib"] == 37
            if crank:
                assert p["frontend"] == "crank" and p["stack"] == "aligned"
                assert "optimization_level" not in p and "tt_mode" not in p
            else:
                assert p["frontend"] == "xla" and p["stack"] == "reference"
                assert p["tt_mode"] == "default"
    assert (
        main(
            [
                "--output",
                str(tmp_path),
                "benchmark",
                "run",
                "--local",
                "full",
                "--patch",
                "compiler-controls",
            ]
        )
        == 1
    )
    assert "--approve-full" in capsys.readouterr().err
    assert not list(tmp_path.iterdir())
    spec, suites = tiers.plan(
        tmp_path,
        "focus",
        mode="inference",
        patches=["compiler-controls"],
        settings={"optimization_level": 2, "conv_tuning": "both-buffers", "fx_fusion": False},
    )
    control, patched = suites.values()
    assert not control["performance_patches"] and patched["performance_patches"]
    assert all(p["fx_fusion"] is False for p in (control["profiles"][0], patched["profiles"][0]))
    assert "conv_tuning" not in control["profiles"][0]


@pytest.mark.parametrize(("cap", "expected"), [("1", 1), ("3", 3), ("auto", 2)])
def test_full_worker_override(tmp_path, capsys, monkeypatch, cap, expected):
    monkeypatch.setattr(scheduler.os, "sched_getaffinity", lambda _: set(range(4)))
    args = ["--output", str(tmp_path), "benchmark", "validate", "--local", "full"]
    assert main([*args, "--workers", cap, "--patch", "compiler-controls", "--json"]) == 0
    stages = json.loads(capsys.readouterr().out)["stages"]
    assert {s["id"]: s["workers"] for s in stages} == {
        "xla-inference-control": expected,
        "xla-inference": expected,
        "crank-inference": 1,
        "xla-backward-control": expected,
        "xla-backward": expected,
        "crank-backward": 1,
    }


@pytest.fixture
def simulator(tmp_path, monkeypatch):
    # Exercise the real campaign checkpoints, scheduler and reports without a TT stack.
    sources = {
        stack: {"workbench": {}, "tt-mlir": {"commit": stack}} for stack in ("reference", "crank")
    }
    for module in (campaign, campaign_runner, jobs):
        monkeypatch.setattr(module, "inspect_sources", lambda stack, *a, **k: (sources[stack], {}))
    monkeypatch.setattr(
        jobs,
        "prepare_stack",
        lambda folder, profiles, *_: ({"build_id": profiles[0].frontend, "runtime": "mock"}, None),
    )
    monkeypatch.setattr(scheduler, "memory_budget", lambda: 30)

    def run(*, cycles=100, failed=False, changed=False, tier="full", **kwargs):
        def capture(p, notify, cancelled, *, run, provenance, tracy, pause=None):
            meta = manifest(run, p, provenance)
            passing = not (failed and p.frontend == "xla" and p.backward == "native")
            meta.update(
                status="completed",
                model_sha256="model",
                fixture_sha256="different" if changed and p.frontend == "crank" else "same",
                numeric_pass=passing,
                fallbacks=[],
                training_quality="pass" if passing else "fail",
                peak_host_rss_bytes=10 * 2**30,
                benchmark={
                    "summary": {
                        "step": {
                            "span_cycles": {
                                "steps": p.steps,
                                "covered": p.steps,
                                "median": cycles if p.optimizations.get("fx_fusion", True) else 75,
                            }
                        }
                    }
                },
            )
            save(run / "manifest.json", meta)
            return 0 if passing else 2

        monkeypatch.setattr(scheduler, "capture", capture)
        spec, suites = tiers.plan(tmp_path, tier, **kwargs)
        folder = campaign.freeze({**spec, "min_free_gib": 0}, suites, tmp_path)
        assert launch(folder, background=False) == 0, status(folder)
        return folder

    return run


@pytest.mark.parametrize(("frontend", "stack"), [("xla", "reference"), ("crank", "crank")])
def test_full_single_frontend_checkpoints_and_reports(simulator, frontend, stack, tmp_path):
    first = simulator(frontend=frontend)
    second = simulator(frontend=frontend, cycles=80)
    state = status(second)
    assert state["frontend"] == frontend and state["source_stack"] == stack
    assert "stack_sources" not in state and state["builds"] == {"stock": frontend}
    result = report(second, first.name)
    assert result["frontend"] == frontend and len(result["comparisons"]) == 16
    for row in result["comparisons"]:
        assert row["frontend"] == frontend and row["saved_pct"] == 20
        assert "transfer" not in row
    campaign_runner.export(second, tmp_path / "report.zip")
    with ZipFile(tmp_path / "report.zip") as archive:
        data = json.loads(archive.read("report.json"))
        assert data["configuration"]["frontend"] == frontend
        rows = list(csv.DictReader(StringIO(archive.read("comparisons.csv").decode())))
        assert len(rows) == 16 and {r["frontend"] for r in rows} == {frontend}


def test_full_baseline_requires_shared_frontend(simulator):
    assert benchmark_frontend({"tier": "full"}) == "both"
    assert benchmark_frontend({"tier": "tune"}) == "xla"
    both = simulator()
    xla = simulator(frontend="xla", cycles=80)
    crank = simulator(frontend="crank")
    with pytest.raises(ValueError, match="shared frontend"):
        report(xla, crank.name)
    for row in report(xla, both.name)["comparisons"]:
        assert row["saved_pct"] == 20 and "transfer" not in row


def test_full_xla_controls_without_crank(simulator):
    folder = simulator(frontend="xla", settings={"fx_fusion": False})
    rows = report(folder)["comparisons"]
    assert len(rows) == 32 and all("transfer" not in row for row in rows)
    assert [r["saved_pct"] for r in rows if r["stage"] == "xla-inference"] == [25] * 8


def test_full_transfer_and_unavailable_results(simulator, capsys, tmp_path):
    first = simulator()
    second = simulator(cycles=80, failed=True)
    state = status(second)
    assert state["builds"] == {"reference": "xla", "crank": "crank"}
    assert state["status"] == "completed"
    assert state["stages"][1]["counts"] == {"mismatch": 8}
    assert (
        main(
            [
                "--output",
                str(tmp_path),
                "benchmark",
                "report",
                second.name,
                "--baseline",
                first.name,
                "--json",
            ]
        )
        == 0
    )
    rows = json.loads(capsys.readouterr().out)["comparisons"]
    assert len(rows) == 32
    for row in rows:
        if row["backward"] == "none":
            assert row["transfer"] == "faster on both" and row["saved_pct"] == 20
            assert row["overrun"]
        else:
            assert row["transfer"] == "insufficient evidence"
            if row["frontend"] == "xla":
                assert "gradient quality" in row["excluded"] and row["saved_pct"] is None
    changed = simulator(cycles=120, changed=True)
    for row in report(changed, first.name)["comparisons"]:
        assert row["transfer"] == "insufficient evidence"
        if row["frontend"] == "crank":
            assert row["comparison"] == "unmatched workloads" and row["saved_pct"] is None
        else:
            assert row["saved_pct"] == -20


def test_control_and_export(simulator, tmp_path):
    folder = simulator(settings={"fx_fusion": False})
    result = report(folder)
    assert "100 → 75 cycles" in summary(result)
    assert len(result["comparisons"]) == 48
    for row in result["comparisons"]:
        if row["stage"] in ("xla-inference", "xla-backward"):
            assert row["saved_pct"] == 25
        elif row["frontend"] == "crank":
            assert "unsupported" in row["transfer"] and row["saved_pct"] is None
    campaign_runner.export(folder, tmp_path / "report.zip")
    with ZipFile(tmp_path / "report.zip") as archive:
        assert json.loads(archive.read("report.json"))["comparisons"] == result["comparisons"]
        rows = list(csv.DictReader(StringIO(archive.read("comparisons.csv").decode())))
        assert len(rows) == 48
        assert rows[16]["saved_pct"] == "25.0"
    standard = simulator(cycles=60)
    assert all(
        "unsupported" in row["transfer"] for row in report(standard, folder.name)["comparisons"]
    )


def test_full_parallel_and_serial_results_are_separate(simulator):
    serial = simulator(workers=1)
    parallel = simulator(cycles=80)
    for row in report(parallel, serial.name)["comparisons"]:
        if row["frontend"] == "xla":
            assert row["comparison"] == "unmatched workloads" and row["saved_pct"] is None
        else:
            assert row["saved_pct"] == 20


def test_shared_full_queue_keeps_builds_and_measurements_separate(tmp_path, monkeypatch):
    spec, suites = tiers.plan(
        tmp_path, "full", frontend="xla", workers=3, patches=["compiler-controls"], overlap=True
    )
    spec.update(min_free_gib=0, build_free_gib=0)
    sources = {"workbench": {}, "tt-mlir": {"commit": "reference"}}
    for module in (campaign, campaign_runner, jobs):
        monkeypatch.setattr(module, "inspect_sources", lambda *a, **k: (sources, {}))
    monkeypatch.setattr(scheduler, "memory_budget", lambda: 24)
    prepared = []

    def prepare(folder, profiles, repos, notify, cancelled, patches):
        build = "patched" if patches else "standard"
        prepared.append(build)
        return {"runtime": "mock", "build_id": build}, None

    monkeypatch.setattr(jobs, "prepare_stack", prepare)
    lock = threading.Lock()
    training_started = threading.Event()
    shared = threading.Barrier(2, timeout=10)
    active = {}
    seen = []

    def capture(p, notify, cancelled, *, run, provenance, tracy, pause):
        key = provenance["campaign_stage"], p.key
        assert provenance["shared_queue"] and provenance["workers"] == 3
        assert prepared == ["standard", "patched"]
        assert (provenance["build_id"] == "standard") == key[0].endswith("-control")
        with lock:
            active[key] = provenance["reservation_gib"]
            assert len(active) <= 3 and sum(active.values()) <= 24
            if scheduler.serial_training(p):
                assert len(active) == 1
            seen.append(key)
        if p.backward == "none" and p.experiment == "alexnet":
            shared.wait()  # both builds are in flight
            if key[0].endswith("-control"):
                assert training_started.wait(10)
        elif p.backward == "native" and not scheduler.serial_training(p):
            training_started.set()
        meta = manifest(run, p, provenance)
        meta.update(
            status="completed",
            model_sha256="model",
            fixture_sha256="fixture",
            numeric_pass=True,
            fallbacks=[],
            training_quality="pass",
            benchmark={
                "summary": {"step": {"span_cycles": {"steps": 1, "covered": 1, "median": 100}}}
            },
        )
        save(run / "manifest.json", meta)
        with lock:
            active.pop(key)
        return 0

    monkeypatch.setattr(scheduler, "capture", capture)
    folder = campaign.freeze(spec, suites, tmp_path)
    assert launch(folder, background=False) == 0, status(folder)
    assert len(seen) == len(set(seen)) == 32
    assert all(name in ("resnet18", "alexnet") and "backward" in stage for stage, name in seen[-4:])
    for stage in status(folder)["stages"]:
        assert stage["counts"] == {"passed": 8}
        suite = load(tmp_path / "suites" / stage["suite"] / "suite.json")
        assert suite["provenance"]["campaign_stage"] == stage["id"]
        assert stage["status"] == "completed"
    rows = report(folder)["comparisons"]
    assert len(rows) == 32 and sum(row["saved_pct"] == 0 for row in rows) == 16


def test_overlap_requires_independent_static_stages(tmp_path):
    with pytest.raises(ValueError, match="independent fixed"):
        tiers.plan(tmp_path, "tune", mode="both", sweep="baseline", overlap=True)
    with pytest.raises(ValueError, match="eligible workers"):
        tiers.plan(tmp_path, "full", workers=1, overlap=True)
    with pytest.raises(ValueError, match="TT-XLA"):
        tiers.plan(tmp_path, "full", frontend="crank", overlap=True)
    spec, suites = tiers.plan(tmp_path, "full", overlap=True)
    assert [s.get("shared_queue", False) for s in spec["stages"]] == [True, True, False, False]
    result = tiers.preview(tmp_path, spec, suites)
    assert result["captures"] == 32 and result["overlap"] == {"workers": 6}
    assert "Shared TT-XLA queue" in tiers.describe(result)


def test_shared_estimate_overlaps_ready_tasks_and_reserves_heavy_training(tmp_path, monkeypatch):
    monkeypatch.setattr(scheduler, "memory_budget", lambda: 100)
    spec, suites = tiers.plan(tmp_path, "full", frontend="xla", workers=4, overlap=True)
    historical = {}
    for data in suites.values():
        for p in tiers.resolve_job(data, tmp_path).profiles:
            key = campaign_runner.estimate_key(
                {**vars(p), "warmup_steps": p.warmup, "measured_steps": p.steps}
            )
            historical[key] = [(10, 100)]
    preview = tiers.preview(tmp_path, spec, suites, history=historical)
    # 14 regular jobs in four waves; two exclusive training captures.
    assert preview["seconds"] == 60
    historical.popitem()
    assert tiers.preview(tmp_path, spec, suites, history=historical)["seconds"] is None


def test_shared_pause_keeps_completed_models(tmp_path, monkeypatch):
    spec, suites = tiers.plan(tmp_path, "focus", mode="both", overlap=True, workers=2)
    spec.update(min_free_gib=0)
    sources = {"workbench": {}, "tt-mlir": {"commit": "test"}}
    for module in (campaign, campaign_runner, jobs):
        monkeypatch.setattr(module, "inspect_sources", lambda *a, **k: (sources, {}))
    monkeypatch.setattr(
        jobs, "prepare_stack", lambda *_: ({"runtime": "mock", "build_id": "id"}, None)
    )
    folder = campaign.freeze(spec, suites, tmp_path)
    started = []

    def capture(p, notify, cancelled, *, run, provenance, tracy, pause):
        if not started:
            (folder / "pause").touch()
        started.append((p.key, p.backward))
        save(
            run / "manifest.json",
            {**manifest(run, p, provenance), "status": "completed", "numeric_pass": True},
        )
        return 0

    monkeypatch.setattr(scheduler, "capture", capture)
    assert launch(folder, background=False) == 1
    assert status(folder)["status"] == "paused" and 0 < len(started) <= 2
    assert launch(folder, background=False) == 0
    assert len(started) == len(set(started)) == 6
    assert len(list((tmp_path / "suites").iterdir())) == 2


def test_tune_screen_and_confirm(simulator):
    folder = simulator(tier="tune", mode="both", sweep="baseline")
    rows = report(folder)["comparisons"]
    assert any(r["noc"] and r["comparison"] == "unchanged" for r in rows)
    assert sum(r["backward"] == "native" for r in rows) == 6


def test_focus_training_comparison(simulator):
    folder = simulator(tier="focus", settings={"fx_fusion": False})
    rows = report(folder)["comparisons"]
    assert len(rows) == 6
    assert all(row["backward"] == "native" and row["training_quality"] == "pass" for row in rows)
    assert [row["saved_pct"] for row in rows] == [None, None, None, 25, 25, 25]


def test_executor_history_and_comparisons_are_separate(simulator, tmp_path):
    diagnostic = simulator(tier="focus", tt_mode="metadata")
    assert "Diagnostics (metadata)" in summary(report(diagnostic))
    preview = tiers.preview(tmp_path, *tiers.plan(tmp_path))
    assert preview["stages"][0]["estimate"]["matched"] == 0
    performance = simulator(tier="focus", cycles=60)
    result = report(performance, diagnostic.name)
    assert "Performance (default)" in summary(result)
    for row in result["comparisons"]:
        assert row["tt_mode"] == "default" and row["baseline_tt_mode"] == "metadata"
        assert "TT-XLA execution modes differ" in row["comparison"]
        assert row["saved_pct"] is None


@pytest.mark.parametrize(
    ("frontend", "expected"),
    [("both", ["reference", "crank"]), ("xla", ["reference"]), ("crank", ["crank"])],
)
def test_full_resume_rechecks_selected_sources(monkeypatch, tmp_path, frontend, expected):
    inspected = []

    def inspect(stack, *_):
        inspected.append(stack)
        return {"workbench": {}, "tt-mlir": {"commit": stack}}, {}

    monkeypatch.setattr(campaign, "inspect_sources", inspect)
    folder = campaign.freeze(*tiers.plan(tmp_path, "full", frontend=frontend), tmp_path)
    assert inspected == expected
    inspected.clear()

    def changed(stack, *_):
        sources, info = inspect(stack)
        if stack == expected[-1]:
            sources["tt-mlir"]["commit"] = "different"
        return sources, info

    monkeypatch.setattr(campaign_runner, "inspect_sources", changed)
    monkeypatch.setattr(campaign_runner.Runner, "execute", lambda _: pytest.fail("started workers"))
    assert launch(folder, background=False) == 1
    assert inspected == expected
    state = status(folder)
    assert state["status"] == "paused" and "sources changed" in state["reason"]
