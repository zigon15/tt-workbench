"""Coordinate a single capture and preserve failed runs for the offline readers."""

import subprocess

from tt_trace.artifacts import load, save

from .report import failure, report
from .runner import execute, prepare


def capture(output, profile, notify):
    run = prepare(output, profile)
    notify("run", path=str(run))
    cfg = load(run / "manifest.json")
    try:
        execute(run, profile.timeout, profile.tt_python)
        cfg["status"] = "completed"
    except (
        OSError,
        RuntimeError,
        ValueError,
        subprocess.SubprocessError,
        KeyboardInterrupt,
    ) as exc:
        cfg.update(status="failed", error=failure(run) or str(exc) or "Interrupted")
        notify("error", message=cfg["error"])
    if (run / "logs/versions.json").exists():
        cfg["versions"] = load(run / "logs/versions.json")
    save(run / "manifest.json", cfg)
    summary = report(run)
    cfg.update(summary)
    save(run / "manifest.json", cfg)
    notify("report", path=str(run / "reports/summary.md"), **summary)
    if not summary["events"] and profile.backend == "ttsim":
        notify(
            "error",
            message="No device records. Check logs/tracy.log and run tt-profile build tracy.",
        )
    if cfg["status"] == "failed" or not summary["events"]:
        return 1
    return 0 if summary["numeric_pass"] else 2
