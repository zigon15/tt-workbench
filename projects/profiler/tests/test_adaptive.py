"""Deterministic admission, history and pressure checks without simulator runs."""

import json
import threading
from dataclasses import replace
from types import SimpleNamespace

import pytest

from profiler import resources, scheduler
from profiler.api import resolve_job
from profiler.campaign import validate
from profiler.capture import manifest
from profiler.cli import parser, request_from_args
from profiler.provenance import digest
from profiler.resources import GIB, Admission, Sample
from tt_experiments import MODELS
from tt_trace.artifacts import load, save
from tt_trace.benchmarks import compare_metric
from tt_trace.ranking import workload


def reading(used, **changes):
    return replace(Sample(38 * GIB, int((38 - used) * GIB), 0, False, (100, 60)), **changes)


def pool(*, peaks=None, workers=10, target=80):
    profiles = [SimpleNamespace(key=str(i)) for i in range(12)]
    policy = Admission(target, workers, 32, {p.key: 5 for p in profiles}, {"11"}, peaks or {})
    return policy, profiles


def test_staggered_growth_and_replacement():
    policy, jobs = pool(peaks={str(i): (3, 3 * GIB) for i in range(10)})
    initial, status = policy.decide(jobs, {}, 0, reading(5))
    assert initial == jobs[:5] and status["queued"] == 7
    running = {p.key: 3 * GIB for p in initial}
    for t in range(1, 20):
        allowed, status = policy.decide(jobs[5:], running, t, reading(20))
        assert not allowed and status["reason"] == "Waiting for stable RAM"
    allowed, status = policy.decide(jobs[5:], running, 20, reading(20, cpu=(200, 90)))
    assert allowed == [jobs[5]] and status["cpu_pct"] == 70
    assert status["growth_bytes"] == 2.5 * GIB
    running["5"] = 3 * GIB
    for t in range(21, 40):
        assert not policy.decide(jobs[6:], running, t, reading(23))[0]
    assert policy.decide(jobs[6:], running, 40, reading(23))[0] == [jobs[6]]
    # Replace a completed worker in the original batch without an extra cooldown.
    allowed, _ = policy.decide(jobs[7:], {"0": 3 * GIB}, 41, reading(8))
    assert allowed == [jobs[7]]


def test_scheduler_admits_one_more_after_stable_window(tmp_path, monkeypatch):
    # Simulate a 5 GiB static budget with seven 1 GiB profiles. Two matching
    # historical results per profile allow dynamic growth with stable readings.
    profiles = resolve_job(
        {
            "version": 1,
            "profiles": [
                {"version": 1, "experiment": "tiny_mlp", "variant": str(i)} for i in range(7)
            ],
        }
    ).profiles
    folder = tmp_path / "suite"
    folder.mkdir()
    state = {
        "suite_id": "test",
        "models": {p.key: {"status": "queued"} for p in profiles},
        "provenance": {"workers": 7, "memory_budget_gib": 5, "adaptive_workers": True},
    }
    clock = 0
    release = threading.Event()
    events = []
    real_wait = scheduler.wait

    def fake_wait(active, **kwargs):
        nonlocal clock
        clock += 1
        if len(active) == 7:
            release.set()
        if release.is_set():
            return real_wait(active, **kwargs)
        assert clock <= 40
        return SimpleNamespace(done=())

    def fake_capture(*args, **kwargs):
        assert release.wait(5)
        return 0

    monkeypatch.setattr(scheduler, "time", SimpleNamespace(monotonic=lambda: clock))
    monkeypatch.setattr(scheduler, "capture", fake_capture)
    monkeypatch.setattr(scheduler, "wait", fake_wait)
    monkeypatch.setattr(resources, "sample", lambda: reading(19))
    monkeypatch.setattr(resources, "private_bytes", lambda *_: GIB // 2)
    monkeypatch.setattr(
        resources, "historical_peaks", lambda *_: {p.key: (2, GIB // 4) for p in profiles}
    )
    assert (
        scheduler.schedule(
            tmp_path, folder, profiles, events.append, lambda *_: False, state, False, None
        )
        == 0
    )
    starts = [e.sample for e in events if e.event == "resources" and e.sample["started"]]
    assert [(s["elapsed_s"], s["active"]) for s in starts] == [(0, 5), (20, 6), (40, 7)]
    assert state["resources"]["peak_workers"] == 7
    assert all(job["reservation_gib"] == 1 for job in state["models"].values())


def test_capacity_and_missing_samples():
    policy, jobs = pool()
    assert policy.decide(jobs, {}, 0, None)[0] == jobs[:1]
    assert not policy.decide(jobs[1:], {"0": 0}, 1, None)[0]
    with pytest.raises(ValueError, match="safety margin"):
        policy.decide(jobs, {}, 2, reading(2, limits=((7 * GIB, 6 * GIB),)))


def test_serial_admission_waits_for_first_profile():
    policy, jobs = pool(workers=1)
    policy.costs["0"] = 9
    assert not policy.decide(jobs, {}, 0, reading(26))[0]
    assert policy.decide(jobs, {}, 1, reading(20))[0] == jobs[:1]


def test_history_can_expand_only_with_live_headroom():
    policy, jobs = pool(peaks={str(i): (2, 3 * GIB) for i in range(6)})
    policy.decide(jobs, {}, 0, reading(5))
    running = {p.key: 3 * GIB for p in jobs[:5]}
    for t in range(1, 21):
        allowed, status = policy.decide(jobs[5:], running, t, reading(27))
    assert not allowed and status["reason"] == "Waiting for headroom"
    # A single low sample is insufficient to start a new worker.
    assert not policy.decide(jobs[5:], running, 21, reading(20))[0]
    assert not policy.decide(jobs[5:], running, 50, reading(20))[0]


def test_history_growth_margin_and_stale_telemetry(tmp_path):
    policy, jobs = pool(peaks={"0": (1, GIB), "1": (2, GIB), "2": (1, 8 * GIB)})
    assert policy.expected("0", running=True) == 5 * GIB
    assert policy.expected("1", running=True) == 1.5 * GIB
    assert policy.expected("1") == 5 * GIB
    assert policy.expected("2") > 8 * GIB
    assert policy.expected("9", running=True) == 5 * GIB
    policy.decide(jobs, {}, 0, reading(5))
    assert policy.decide(jobs[5:], {"1": 0}, 1, reading(18))[1]["growth_bytes"] == 5 * GIB
    logs = tmp_path / "logs"
    logs.mkdir()
    assert resources.private_bytes(tmp_path, 1) == 0
    save(logs / "worker-memory.json", {"anonymous_bytes": GIB, "sampled_at": 1})
    assert resources.private_bytes(tmp_path, 2) == GIB
    assert resources.private_bytes(tmp_path, 5) == 0


def test_pressure_stability_and_exclusive_training():
    policy, jobs = pool(workers=6)
    assert not policy.decide(jobs, {}, 0, reading(35))[0]
    assert not policy.decide(jobs, {}, 1, reading(10, stalled=True))[0]
    assert not policy.decide(jobs, {}, 2, reading(10, swap=1))[0]
    first, _ = policy.decide(jobs, {}, 3, reading(5, swap=1))
    running = {p.key: 4 * GIB for p in first}
    for t in range(4, 31):
        assert not policy.decide(jobs[5:], running, t, reading(20 + t % 2))[0]
    for t in range(31, 51):
        allowed, status = policy.decide(jobs[5:], running, t, reading(28))
        assert not allowed  # five more GiB can still be needed by the active workers
    assert status["reason"] == "RAM target"
    assert not policy.decide(jobs[5:], running, 51, None)[0]
    assert not policy.decide(jobs[5:], {"11": GIB}, 52, reading(10))[0]
    assert not policy.decide([jobs[11]], running, 53, reading(10))[0]
    assert policy.decide([jobs[11]], {}, 54, reading(10))[0] == [jobs[11]]
    assert not policy.decide(jobs[6:], {str(i): 4 * GIB for i in range(6)}, 55, reading(10))[0]
    assert pool(workers=1)[0].decide(jobs, {}, 0, reading(5))[0] == [jobs[0]]


def test_linux_host_and_nested_cgroup_limits(tmp_path):
    proc = tmp_path / "proc"
    root = tmp_path / "cgroup"
    (proc / "self").mkdir(parents=True)
    (proc / "pressure").mkdir()
    (proc / "self/cgroup").write_text("0::/user/jobs\n")
    (proc / "meminfo").write_text("MemTotal: 41943040 kB\nMemAvailable: 33554432 kB\n")
    (proc / "vmstat").write_text("pswpin 2\npswpout 3\n")
    (proc / "stat").write_text("cpu 20 10 20 45 5 0 0 0\n")
    assert resources.sample(proc, root) == Sample(40 * GIB, 32 * GIB, 5, False, (100, 50))
    (root / "user/jobs").mkdir(parents=True)
    (root / "cgroup.controllers").touch()
    (root / "user/jobs/memory.max").write_text("max")
    (root / "user/memory.max").write_text(str(12 * GIB))
    (root / "user/memory.current").write_text(str(9 * GIB))
    (proc / "pressure/memory").write_text("full avg10=0.25 avg60=0.00 total=99\n")
    sample = resources.sample(proc, root)
    assert sample == Sample(
        12 * GIB, 3 * GIB, 5, True, (100, 50), "cgroup", ((40 * GIB, 32 * GIB),)
    )
    assert sample.headroom(90) == -GIB
    (proc / "meminfo").write_text("invalid")
    assert resources.sample(proc, root) is None


def test_history_requires_same_build_model_and_configuration(tmp_path):
    p = resolve_job(
        {"version": 1, "experiment": "tiny_mlp", "backend": "ttsim", "backward": "none", "size": 32}
    ).profiles[0]
    info = {"build_id": "a"}
    for n in range(7):
        suite = tmp_path / "suites" / str(n)
        run = suite / "models" / p.key
        run.mkdir(parents=True)
        save(
            suite / "suite.json", {"models": {p.key: {"status": "failed" if n == 6 else "passed"}}}
        )
        meta = manifest(run, p, info)
        meta.update(
            status="completed",
            numeric_pass=True,
            fallbacks=[],
            peak_host_rss_bytes=(n + 1) * GIB,
            model_sha256=digest(MODELS[p.experiment].source),
        )
        meta.update(
            [
                {},
                {},
                {"provenance": {"build_id": "b"}},
                {"size": 64},
                {"optimizations": {"const_eval_cpu": False}},
                {"source_changed": True},
                {"status": "failed"},
            ][n]
        )
        save(run / "manifest.json", meta)
    assert resources.historical_peaks(tmp_path, [p], info) == {p.key: (2, 7 * GIB)}


def test_history_keeps_previous_peak_and_skips_missing_attempts(tmp_path):
    p = resolve_job({"version": 1, "experiment": "tiny_mlp"}).profiles[0]
    suite = tmp_path / "suites" / "test"
    original = suite / "models" / p.key
    latest = suite / "reruns" / "second" / "models" / p.key
    current = {
        "status": "passed",
        "rerun_id": "second",
        "previous": [{"status": "failed"}, {"status": "passed", "rerun_id": "second"}],
    }
    for run, peak in [(original, 3), (latest, 1)]:
        run.mkdir(parents=True)
        save(
            run / "manifest.json",
            {
                **manifest(run, p, {}),
                "model_sha256": digest(MODELS[p.experiment].source),
                "peak_host_rss_bytes": peak * GIB,
                "numeric_pass": run == latest,
                "status": "completed" if run == latest else "failed",
            },
        )
    save(
        suite / "suite.json",
        {"models": {"missing": {"status": "cancelled"}, p.key: current}},
    )
    assert resources.historical_peaks(tmp_path, [p], {}) == {p.key: (1, 3 * GIB)}
    assert [job for _, job in resources.history(tmp_path)] == [current]


def test_adaptive_cli_campaign_and_identity(tmp_path):
    args = ["suite", "--models", "tiny_cnn", "--adaptive-workers", "--ram-target", "78"]
    job = resolve_job(request_from_args(parser().parse_args(args)))
    assert job.suite["adaptive_workers"] and job.suite["ram_target"] == 78
    assert job.suite["workers"] == 10
    cfg = {
        "version": 1,
        "profiles": [
            {"version": 1, "experiment": "resnet18", "backend": "ttsim", "backward": "none"}
        ],
    }
    for invalid in (
        {"ram_target": 80},
        {"adaptive_workers": 1},
        {"adaptive_workers": True, "ram_target": True},
        {"adaptive_workers": True, "ram_target": 91},
    ):
        with pytest.raises(ValueError):
            resolve_job({**cfg, **invalid})
    path = tmp_path / "campaign.json"
    save(
        path,
        {
            "version": 1,
            "name": "test",
            "adaptive_workers": True,
            "ram_target": 80,
            "stages": [
                {"id": "one", "config": cfg, "screen": True},
                {"id": "two", "confirm": "one", "workers": 1},
                {"id": "three", "config": cfg, "adaptive_workers": False},
            ],
        },
    )
    _, stages = validate(path, tmp_path)
    assert stages["one"]["workers"] == 10 and stages["two"]["workers"] == 1
    assert stages["two"]["ram_target"] == 80 and "ram_target" not in stages["three"]
    suite = tmp_path / "adaptive.json"
    save(suite, {**cfg, "workers": 1, "adaptive_workers": True, "ram_target": 70})
    flags = ["suite", "--config", str(suite)]
    serial = request_from_args(parser().parse_args([*flags, "--screen"]))
    assert serial["workers"] == 1 and serial["ram_target"] == 70
    static_suite = request_from_args(parser().parse_args([*flags, "--no-adaptive-workers"]))
    assert not static_suite["adaptive_workers"] and "ram_target" not in static_suite
    static = {"provenance": {"workers": 6}}
    adaptive = {"provenance": {"workers": 6, "adaptive_workers": True, "ram_target": 80}}
    assert workload(static) != workload(adaptive)
    assert (
        "adaptive scheduling" in compare_metric(static, adaptive, "step", "cycles", 5)["warnings"]
    )
    limited = {"provenance": {**adaptive["provenance"], "workers": 2}}
    assert (
        "adaptive scheduling" in compare_metric(adaptive, limited, "step", "cycles", 5)["warnings"]
    )


def test_retry_and_rerun_reuse_scheduling(tmp_path):
    suite = tmp_path / "suites" / "trial"
    suite.mkdir(parents=True)
    settings = {"workers": 3, "adaptive_workers": True, "ram_target": 72}
    save(
        suite / "configuration.json",
        {"version": 1, **settings, "profiles": [{"version": 1, "experiment": "tiny_mlp"}]},
    )
    save(
        suite / "suite.json",
        {
            "version": 1,
            "suite_id": suite.name,
            "status": "failed",
            "models": {"tiny_mlp": {"status": "failed"}},
        },
    )
    base = ["suite", "--output", str(tmp_path)]
    rerun = [*base, "--rerun", suite.name, "--models", "tiny_mlp"]
    for flags in (rerun, [*base, "--retry", suite.name]):
        job = resolve_job(request_from_args(parser().parse_args(flags)), tmp_path)
        assert settings.items() <= job.suite.items()
    with pytest.raises(ValueError, match="no configuration overrides"):
        request_from_args(parser().parse_args([*rerun, "--ram-target", "90"]))


@pytest.mark.parametrize("pause", [False, True])
def test_live_scheduler_can_pause_or_cancel_under_pressure(tmp_path, monkeypatch, pause):
    profile = resolve_job({"version": 1, "experiment": "tiny_mlp"}).profiles[0]
    monkeypatch.setattr(resources, "sample", lambda: reading(36))
    monkeypatch.setattr(
        scheduler, "capture", lambda *a, **kw: pytest.fail("started under pressure")
    )
    folder = tmp_path / str(pause)
    folder.mkdir()
    events = []
    state = {
        "models": {profile.key: {"status": "queued"}},
        "suite_id": "test",
        "provenance": {"adaptive_workers": True, "workers": 1},
    }
    result = scheduler.schedule(
        tmp_path,
        folder,
        [profile],
        events.append,
        lambda *_: bool(events) and not pause,
        state,
        False,
        None,
        pause=lambda: bool(events) and pause,
    )
    assert result == (1 if pause else 130)
    assert load(folder / "suite.json")["models"][profile.key]["status"] == (
        "skipped" if pause else "cancelled"
    )
    sample = json.loads((folder / "resources.jsonl").read_text().splitlines()[0])
    assert sample["reason"] == "RAM safety margin" and not sample["active"]
