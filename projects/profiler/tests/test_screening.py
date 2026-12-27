"""Worker limits, isolation and cancellation."""

import subprocess
import threading

import pytest

from profiler import activity, runner, scheduler
from profiler.api import Progress, resolve_job
from profiler.cli import main, parser, request_from_args
from tt_trace.artifacts import load, save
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
    assert main(["suite", "--config", str(config), "--output", str(tmp_path), "--allow-dirty"]) == 1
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
