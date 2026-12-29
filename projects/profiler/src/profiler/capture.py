"""Lifecycle of one capture. All PyTorch work runs in isolated processes."""

import hashlib
import json
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass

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


def execution_digest(run, cfg):
    """Bind the completed execution to the inputs consumed by offline reporting."""
    files = ["inputs/eager.pt", "inputs/fixture.pt", "traces/phases.jsonl"]
    files.append("traces/messages.csv" if cfg["backend"] == "ttsim" else "traces/cpu.jsonl")
    phases = ["forward"] if cfg["backward"] == "none" else ["forward", "backward"]
    expected = [(step, phase) for step in range(cfg["total_steps"]) for phase in phases]
    files.extend(f"tensors/{step}_{phase}.pt" for step, phase in expected)
    if any(not (run / name).is_file() for name in files):
        return None
    paths = [run / "logs/worker.log"]
    for folder in ("inputs", "graphs", "tensors", "traces", "reports/compiler"):
        paths.extend((run / folder).rglob("*"))
    hashes = {}
    for path in paths:
        if path.is_symlink():
            return None
        if path.is_file():
            with path.open("rb") as stream:
                hashes[str(path.relative_to(run))] = hashlib.file_digest(
                    stream, "sha256"
                ).hexdigest()
    with (run / "traces/phases.jsonl").open() as stream:
        if [(row["step"], row["phase"]) for row in map(json.loads, stream)] != expected:
            return None
    mutable = {"status", "stage", "cancelled", "error", "execution_sha256"}
    identity = {key: value for key, value in cfg.items() if key not in mutable}
    return hashlib.sha256(json.dumps([identity, hashes], sort_keys=True).encode()).hexdigest()


def publish_report(run, notify, cancelled):
    run_stage(
        run,
        [sys.executable, "-m", "profiler.report", run],
        "Checking tensors and building reports",
        notify,
        cancelled,
        log_name="report",
    )


@dataclass(frozen=True)
class PendingReport:
    """A checkpointed capture whose worker has exited and released its slot."""

    finish: Callable[[], int]


def capture(profile, notify, cancelled, *, run, provenance, tracy, pause=None):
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
    # Only a successful worker and a complete set of synchronized phases
    # can issue a checkpoint. Never infer completion from partial traces.
    if (
        provenance.get("campaign_id")
        and not cfg.get("error")
        and (checksum := execution_digest(run, cfg))
    ):
        cfg["execution_sha256"] = checksum
    save(path, cfg)
    if cfg.get("execution_sha256") and provenance.get("async_reports"):
        queued = time.monotonic()
        notify(Progress("Waiting for report worker"))
        return PendingReport(lambda: finish_report(run, cfg, monitor, pause, queued))
    return finish_report(run, cfg, monitor, pause)


def finish_report(run, cfg, monitor, pause, queued=None):
    path = run / "manifest.json"
    notify, cancelled = monitor.event, monitor.poll
    worker_error = cfg.get("error")
    started = time.monotonic()
    try:
        # Allow partial results to be inspected even when a worker crashed.
        def stop_report():
            return cancelled() or (pause and cfg.get("execution_sha256") and pause())

        if stop_report():
            raise KeyboardInterrupt
        publish_report(run, notify, stop_report)
        cfg = load(path)
        if queued is not None:
            cfg["compilation"]["report_wait_s"] = started - queued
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
        if not cfg.get("execution_sha256"):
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
