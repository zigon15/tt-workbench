"""Coordinate a single capture and preserve failed runs for the offline readers."""

import subprocess

from tt_trace.artifacts import load, save

from .report import failure, report
from .runner import execute, prepare


def capture(output, profile, notify, cancelled=lambda: False):
    notify("progress", message="Preparing inputs and eager CPU reference")
    run = prepare(output, profile)
    notify("run", path=str(run))
    cfg = load(run / "manifest.json")
    try:
        if cancelled():
            raise KeyboardInterrupt
        notify("progress", message="Starting worker")
        execute(run, profile.timeout, profile.tt_python, notify, cancelled)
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
        return 1
    cfg.update(summary)
    save(run / "manifest.json", cfg)
    notify("report", path=str(run / "reports/summary.md"), **summary)
    if not summary["events"] and profile.backend == "ttsim" and cfg["status"] == "completed":
        notify(
            "error",
            message="No device records. Check logs/tracy.log and run tt-profile build tracy.",
        )
    if cfg["status"] == "failed" or not summary["events"]:
        return 1
    return 0 if summary["numeric_pass"] else 2
