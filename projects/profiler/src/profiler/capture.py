"""Coordinate a single capture and preserve failed runs for the offline readers."""

import subprocess
from threading import Lock

from tt_trace.artifacts import load, save

from .report import failure, report
from .runner import execute, prepare

_fixture_lock = Lock()


def record_failure(run, profile, provenance, error, *, cancelled=False):
    """Preserve an early failure without fabricating a fixture or trace."""
    from tt_trace.artifacts import run_id

    save(
        run / "manifest.json",
        {
            "format": 1,
            "run_id": run_id(run),
            "profile": profile.preset(),
            "experiment": profile.experiment,
            "backend": profile.backend,
            "steps": profile.steps + profile.warmup,
            "warmup": profile.warmup,
            "measured_steps": profile.steps,
            "provenance": provenance,
            "status": "failed",
            "cancelled": cancelled,
            "error": error,
            "stage": "setup",
            "numeric_pass": None,
            "events": 0,
        },
    )
    (run / "reports/summary.md").write_text(f"# {profile.experiment}\n\nFailure: {error}\n")
    (run / "logs/setup.log").write_text(error + "\n")


def capture(output, profile, notify, cancelled=lambda: False, *, run=None, provenance=None):
    notify("progress", message="Preparing inputs and eager CPU reference")
    # Seeding and thread counts are process-wide in eager PyTorch. Only the
    # short fixture stage is serialized; workers run in independent processes.
    with _fixture_lock:
        run = prepare(output, profile, run=run, provenance=provenance)
    notify("run", path=str(run))
    cfg = load(run / "manifest.json")
    try:
        if cancelled():
            raise KeyboardInterrupt
        notify("progress", message="Starting worker")
        execute(run, profile.timeout, notify, cancelled)
        if cancelled():
            raise KeyboardInterrupt
        cfg["status"] = "completed"
    except (
        OSError,
        RuntimeError,
        ValueError,
        subprocess.SubprocessError,
        KeyboardInterrupt,
    ) as exc:
        cfg.update(status="failed", error=failure(run) or str(exc) or "Interrupted")
        if isinstance(exc, KeyboardInterrupt):
            cfg.update(cancelled=True, error="Capture cancelled")
        notify("error", message=cfg["error"])
    if (run / "logs/versions.json").exists():
        cfg["versions"] = load(run / "logs/versions.json")
    save(run / "manifest.json", cfg)
    notify("progress", message="Checking tensors and building reports")
    try:
        summary = report(run)
    except (OSError, ValueError, KeyError, RuntimeError, EOFError) as exc:
        cfg.update(status="failed", error=f"Report failed: {exc}")
        save(run / "manifest.json", cfg)
        notify("error", message=cfg["error"])
        return 130 if cfg.get("cancelled") else 1
    if not summary["events"] and cfg["status"] == "completed":
        message = (
            "No device records. Check logs/tracy.log and run tt-profile build tracy."
            if profile.backend == "ttsim"
            else "No CPU operations recorded."
        )
        cfg = load(run / "manifest.json")
        cfg.update(status="failed", error=message)
        save(run / "manifest.json", cfg)
        notify("error", message=message)
    notify("report", path=str(run / "reports/summary.md"), **summary)
    if cfg.get("cancelled"):
        return 130
    if cfg["status"] == "failed" or not summary["events"]:
        return 1
    return 0 if summary["numeric_pass"] else 2
