"""Lifecycle of one capture. All PyTorch work runs in isolated processes."""

import subprocess
import sys
import time
from dataclasses import asdict

from tt_experiments import MODELS
from tt_trace.artifacts import RUN_FORMAT, load, run_id, save
from tt_trace.compilation import collect
from tt_trace.worker_log import read_worker_log

from .activity import Monitor, record_peak
from .events import Failure, Progress, Report, RunStarted
from .process import run_stage
from .runner import execute, prepare

CAPTURE_ERRORS = (
    OSError,
    RuntimeError,
    ValueError,
    KeyError,
    EOFError,
    subprocess.SubprocessError,
    KeyboardInterrupt,
)


def manifest(run, profile, provenance):
    cfg = {key: value for key, value in asdict(profile).items() if value is not None}
    if profile.reference:
        cfg.update(reference=str(profile.reference), reference_id=run_id(profile.reference))
    cfg.update(
        format=RUN_FORMAT,
        run_id=run_id(run),
        provenance=provenance,
        model_title=MODELS[profile.experiment].title,
        status="running",
        total_steps=profile.steps + profile.warmup,
        measured_steps=cfg.pop("steps"),
        warmup_steps=cfg.pop("warmup"),
    )
    return cfg


def record_failure(run, profile, provenance, error, *, cancelled=False):
    """Preserve early diagnostics without fabricating a fixture or a trace."""
    cfg = manifest(run, profile, provenance)
    cfg.update(status="failed", cancelled=cancelled, error=error, stage="setup", events=0)
    save(run / "manifest.json", cfg)
    (run / "reports/summary.md").write_text(f"# {profile.experiment}\n\nFailure: {error}\n")
    (run / "logs/setup.log").write_text(error + "\n")


def capture(profile, notify, cancelled, *, run, provenance, tracy):
    path = run / "manifest.json"
    monitor = Monitor(run, notify, cancelled)
    notify, cancelled = monitor.event, monitor.poll
    try:
        prepare(run, manifest(run, profile, provenance), tracy)
        notify(RunStarted(run))
        started = time.monotonic()
        run_stage(
            run,
            [sys.executable, "-m", "profiler.fixtures", run],
            "Preparing inputs and eager CPU reference",
            notify,
            cancelled,
            log_name="fixtures",
        )
        cfg = load(path)
        stats = cfg.setdefault("compilation", {})
        stats["fixtures_s"] = time.monotonic() - started
        monitor.refresh(cfg.get("peak_host_rss_bytes"))
    except CAPTURE_ERRORS as exc:
        stopped = isinstance(exc, KeyboardInterrupt)
        error = "Capture cancelled" if stopped else str(exc)
        record_failure(run, profile, provenance, error, cancelled=stopped)
        notify(Failure(error))
        return 130 if stopped else 1
    started = time.monotonic()
    try:
        if cancelled():
            raise KeyboardInterrupt
        notify(Progress("Starting worker"))
        execute(run, cfg, notify, cancelled, tracy)
        if cancelled():
            raise KeyboardInterrupt
    except CAPTURE_ERRORS as exc:
        if isinstance(exc, KeyboardInterrupt):
            cfg.update(status="failed", cancelled=True, error="Capture cancelled")
        else:
            cfg["error"] = read_worker_log(run).error or str(exc) or "Worker failed"
        notify(Failure(cfg["error"]))
    stats["execution_s"] = time.monotonic() - started
    stats.update(collect(run, cfg))
    record_peak(cfg, "worker", monitor.worker_peak())
    monitor.refresh(cfg.get("peak_host_rss_bytes"))
    if (run / "logs/versions.json").exists():
        cfg["versions"] = load(run / "logs/versions.json")
    if cfg.get("cancelled"):
        save(path, cfg)
        return 130
    cfg["stage"] = "report"
    save(path, cfg)
    worker_error = cfg.get("error")
    started = time.monotonic()
    try:
        # Allow partial results to be inspected even when a worker crashed.
        run_stage(
            run,
            [sys.executable, "-m", "profiler.report", run],
            "Checking tensors and building reports",
            notify,
            cancelled,
            log_name="report",
        )
        cfg = load(path)
        cfg["compilation"].update(
            report_s=time.monotonic() - started, capture_s=time.monotonic() - monitor.start
        )
        save(path, cfg)
    except CAPTURE_ERRORS as exc:
        if isinstance(exc, KeyboardInterrupt):
            cfg.update(cancelled=True, error="Capture cancelled")
        else:
            cfg["error"] = " ".join(filter(None, [cfg.get("error"), f"Report failed: {exc}"]))
        cfg["status"] = "failed"
        cfg.pop("stage", None)
        save(path, cfg)
        notify(Failure(cfg["error"]))
        return 130 if cfg.get("cancelled") else 1
    monitor.refresh(cfg.get("peak_host_rss_bytes"))
    if not worker_error and cfg.get("error"):
        notify(Failure(cfg["error"]))
    notify(
        Report(
            run / "reports/summary.md",
            cfg["events"],
            cfg["attribution"],
            cfg["numeric_pass"],
            cfg.get("mock_dispatches"),
            cfg.get("training_quality"),
        )
    )
    if cfg["status"] == "failed":
        return 1
    return 0 if cfg["numeric_pass"] else 2
