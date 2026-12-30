"""Worker limits, isolation and selecting full traces from a screen."""

import subprocess
import threading

import pytest

from profiler import activity, runner, scheduler
from profiler.api import Progress, resolve_job
from profiler.capture import manifest
from profiler.cli import main, parser, request_from_args
from profiler.sweeps import confirmation
from tt_trace.artifacts import load, save, saved_profile
from tt_trace.benchmarks import compare_metric


def request(*args):
    return request_from_args(parser().parse_args(args))


def test_limits_and_preset_overrides(tmp_path):
    path = tmp_path / "preset.json"
    profile = {
        "version": 1,
        "backend": "ttsim",
        "experiment": "resnet18",
        "timeout": 90,
        "noc": True,
        "profiler_program_support_count": 789,
    }
    for suite in (False, True):
        save(path, {"version": 1, "profiles": [profile]} if suite else profile)
        args = ["suite" if suite else "run", "--config", str(path)]
        assert resolve_job(request(*args)).profiles[0].timeout == 90
        assert resolve_job(request(*args, "--timeout", "15")).profiles[0].timeout == 15
        spec = resolve_job(request(*args, "--no-timeout", "--capture-mode", "benchmark")).profiles[
            0
        ]
        assert spec.timeout is None and spec.device_timing and not spec.noc
        assert spec.profiler_program_support_count == 789
        minimal = resolve_job(request(*args, "--no-noc")).profiles[0]
        assert not minimal.device_timing and minimal.profiler_program_support_count is None
        assert resolve_job(request(*args, "--capture-mode", "full")).profiles[0].noc
    with pytest.raises(ValueError, match="configuration overrides"):
        request("suite", "--rerun", "trial", "--models", "resnet18", "--no-timeout")
    with pytest.raises(ValueError, match="device timing"):
        resolve_job({**profile, "device_timing": False})


def test_unlimited_wait_is_still_cancellable(tmp_path, monkeypatch):
    (tmp_path / "logs").mkdir()
    (tmp_path / "logs/worker.log").touch()

    class Worker:
        args = ("worker",)
        returncode = None
        waits = 0

        def wait(self, timeout):
            assert 0 < timeout <= 0.25
            self.waits += 1
            raise subprocess.TimeoutExpired(self.args, timeout)

    worker = Worker()
    with pytest.raises(KeyboardInterrupt):
        runner.wait_worker(
            worker, tmp_path, None, None, lambda: worker.waits == 3, steps=1, training=False
        )
    times = iter([1, 999])
    monkeypatch.setattr(runner.time, "monotonic", lambda: next(times))
    with pytest.raises(subprocess.TimeoutExpired):
        runner.wait_worker(worker, tmp_path, 30, None, lambda: False, steps=1, training=False)


def test_activity_reports_quiet_logs_without_cancelling(tmp_path, monkeypatch):
    now = 100
    monkeypatch.setattr(activity.time, "monotonic", lambda: now)
    logs = tmp_path / "logs"
    logs.mkdir()
    updates = []
    monitor = activity.Monitor(tmp_path, updates.append, lambda: False)
    monitor.event(Progress("Starting worker"))
    now += 301
    save(logs / "worker-rss.json", 1024)
    assert not monitor.poll()
    assert updates[-1].warning and updates[-1].idle_s == 301
    assert updates[-1].peak_host_rss_bytes == 1024
    (logs / "runtime.log").write_text("running")
    now += 5
    assert not monitor.poll()
    assert updates[-1].elapsed_s == 306 and updates[-1].idle_s == 0
    assert not updates[-1].warning


def test_instrumentation_modes_isolate_environment(tmp_path, monkeypatch):
    (tmp_path / "traces").mkdir()
    monkeypatch.setenv("TT_METAL_DEVICE_PROFILER_NOC_EVENTS", "1")
    monkeypatch.setenv("TT_METAL_DEVICE_PROFILER_NOC_EVENTS_RPT_PATH", "outside")
    monkeypatch.setenv("TT_METAL_DEVICE_PROFILER", "1")
    cfg = {"provenance": {"build_id": "abc"}, "noc": False}
    minimal = runner.simulator_env(tmp_path, cfg, "8080")
    assert "TT_METAL_DEVICE_PROFILER" not in minimal
    benchmark = runner.simulator_env(tmp_path, {**cfg, "device_timing": True}, "8080")
    assert benchmark["TT_METAL_DEVICE_PROFILER"] == benchmark["TT_METAL_MEM_PROFILER"] == "1"
    assert benchmark["TT_METAL_PROFILER_MID_RUN_DUMP"] == "1"
    assert not any(k.startswith("TT_METAL_DEVICE_PROFILER_NOC_EVENTS") for k in benchmark)
    assert not (tmp_path / "traces/noc").exists()
    full = runner.simulator_env(tmp_path, {**cfg, "noc": True}, "8080")
    assert full["TT_METAL_DEVICE_PROFILER_NOC_EVENTS"] == "1"
    assert full["TT_METAL_CACHE"] != benchmark["TT_METAL_CACHE"]
    original = {"noc": True}
    assert (
        "device timing"
        not in compare_metric(original, {**original, "device_timing": True}, "step", "cycles", 5)[
            "warnings"
        ]
    )
    assert (
        "device timing"
        in compare_metric(cfg, {**cfg, "device_timing": True}, "step", "cycles", 5)["warnings"]
    )


def test_six_slots_respect_budget_and_individual_cancel(tmp_path, monkeypatch):
    profiles = [{"version": 1, "experiment": "tiny_mlp", "variant": str(i)} for i in range(7)]
    config = tmp_path / "test.json"
    save(config, {"version": 1, "profiles": profiles})
    started = []
    barrier = threading.Barrier(2)

    def fake(profile, notify, cancelled, *, run, provenance, tracy):
        started.append(profile.key)
        assert provenance["workers"] == 6
        state = load(run.parents[1] / "suite.json")
        assert sum(j["status"] == "running" for j in state["models"].values()) <= 2
        if profile.variant in ("0", "1"):
            if profile.variant == "0":
                assert (
                    main(
                        [
                            "cancel",
                            provenance["suite_id"],
                            "--models",
                            "tiny_mlp--0",
                            "tiny_mlp--6",
                            "--output",
                            str(tmp_path),
                        ]
                    )
                    == 0
                )
            barrier.wait(5)
        save(run / "manifest.json", {"status": "failed" if cancelled() else "completed"})
        return 130 if cancelled() else 0

    monkeypatch.setattr(scheduler, "memory_budget", lambda: 2)
    monkeypatch.setattr(scheduler, "capture", fake)
    assert (
        main(
            [
                "suite",
                "--purpose",
                "verification",
                "--config",
                str(config),
                "--output",
                str(tmp_path),
                "--allow-dirty",
            ]
        )
        == 1
    )
    state = load(next(tmp_path.glob("suites/*/suite.json")))
    assert "tiny_mlp--6" not in started
    assert [j["status"] for j in state["models"].values()] == [
        "cancelled",
        *(["passed"] * 5),
        "cancelled",
    ]
    assert (
        main(["cancel", state["suite_id"], "--models", "tiny_mlp--1", "--output", str(tmp_path)])
        == 1
    )


def save_screen(tmp_path, job, *, invalid=False):
    folder = tmp_path / "suites/screen"
    folder.mkdir(parents=True)
    info = {"build_id": "common"}
    state = {"status": "mismatch", "models": {}, "provenance": info}
    save(folder / "suite.json", state)
    save(
        folder / "configuration.json", {**job.suite, "profiles": [p.preset() for p in job.profiles]}
    )
    for index, p in enumerate(job.profiles):
        run = folder / "models" / p.key
        run.mkdir(parents=True)
        meta = manifest(run, p, info)
        meta.update(
            status="completed",
            numeric_pass=True,
            fixture_sha256="fixture",
            model_sha256="model",
            fallbacks=[],
        )
        meta["benchmark"] = {
            "summary": {"step": {"span_cycles": {"median": 100 - index, "steps": 1, "covered": 1}}}
        }
        state["models"][p.key] = {"status": "passed"}
        if invalid and index == 7:
            meta["fallbacks"] = ["aten.add"]
        if invalid and index == 6:
            meta["benchmark"]["summary"]["step"]["span_cycles"]["covered"] = 0
        if invalid and index == 5:
            meta["numeric_pass"] = False
        assert saved_profile(meta) == p.preset()
        save(run / "manifest.json", meta)
    save(folder / "suite.json", state)
    return folder


def test_confirmation_selects_top_three_and_control(tmp_path):
    args = [
        "suite",
        "--models",
        "resnet18",
        "--backend",
        "ttsim",
        "--forward-only",
        "--compiler-sweep",
        "baseline",
    ]
    job = resolve_job(request(*args, "--screen"))
    assert job.suite["workers"] == 6
    assert all(p.device_timing and not p.noc and p.warmup == p.steps == 1 for p in job.profiles)
    assert resolve_job(request(*args)).profiles == job.profiles
    folder = save_screen(tmp_path, job, invalid=True)
    args = ["suite", "--confirm", "screen", "--output", str(tmp_path)]
    full = resolve_job(request(*args))
    assert full.suite["workers"] == 6
    assert [p.key for p in full.profiles] == [job.profiles[i].key for i in (4, 3, 2, 0)]
    assert all(p.noc and p.device_timing and p.steps == 3 and p.warmup == 1 for p in full.profiles)
    for count in (1, 2, "auto"):
        limited = resolve_job(request(*args, "--workers", str(count)))
        assert limited.suite["workers"] == count and limited.profiles == full.profiles
    with pytest.raises(ValueError, match="Workers"):
        resolve_job(request(*args, "--workers", "0"))
    with pytest.raises(ValueError, match="fixed"):
        request(*args, "--workers", "2", "--steps", "1")
    state = load(folder / "suite.json")
    save(folder / "suite.json", {**state, "source_changed": True})
    with pytest.raises(ValueError, match="stable"):
        confirmation(folder)


def test_adaptive_confirmation_keeps_explicit_cap(tmp_path):
    flags = ["suite", "--models", "resnet18", "--backend", "ttsim", "--forward-only", "--screen"]
    job = resolve_job(request(*flags, "--adaptive-workers", "--ram-target", "75", "--workers", "2"))
    save_screen(tmp_path, job)
    confirm = ["suite", "--output", str(tmp_path), "--confirm", "screen"]
    for args in ([], ["--adaptive-workers"]):
        full = resolve_job(request(*confirm, *args))
        assert full.suite["workers"] == 2 and full.suite["ram_target"] == 75
    assert request(*confirm, "--workers", "1")["workers"] == 1
    static = request(*confirm, "--no-adaptive-workers")
    assert static["workers"] == 6 and "ram_target" not in static


def test_combined_sweeps_share_slots_and_keep_separate_shortlists(tmp_path, monkeypatch):
    args = ["suite", "--models", "resnet18", "--backend", "ttsim", "--forward-only", "--screen"]
    flags = ["--compiler-sweep", "baseline", "--compiler-sweep", "stock"]
    job = resolve_job(request(*args, *flags))
    assert len(job.profiles) == 8 + 4
    assert len({p.key for p in job.profiles}) == len(job.profiles)
    folder = save_screen(tmp_path, job)
    full = resolve_job(confirmation(folder))
    expected = (7, 6, 5, 0, 11, 10, 9, 8)
    assert [p.key for p in full.profiles] == [job.profiles[i].key for i in expected]
    assert all(p.noc and p.steps == 3 and p.timeout is None for p in full.profiles)
    state = {
        "models": {p.key: {"status": "queued"} for p in full.profiles},
        "provenance": {"workers": scheduler.worker_count(full.profiles, full.suite["workers"])},
        "suite_id": "full",
    }
    first = threading.Barrier(6)
    slots = set()

    def capture(p, *args, provenance, **kwargs):
        if provenance["slot"] not in slots:
            slots.add(provenance["slot"])
            first.wait(5)
        return 0

    monkeypatch.setattr(scheduler, "memory_budget", lambda: 48)
    monkeypatch.setattr(scheduler, "capture", capture)
    assert (
        scheduler.schedule(
            tmp_path,
            tmp_path / "full",
            full.profiles,
            lambda _: None,
            lambda *_: False,
            state,
            False,
            None,
        )
        == 0
    )
    assert slots == set(range(6))
    with pytest.raises(ValueError, match="only once"):
        request(*args, *flags, "--compiler-sweep", "stock")
    with pytest.raises(ValueError, match="no-patches"):
        request(*args, *flags, "--patch", "compiler-controls")
