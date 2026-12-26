"""Prepare and finalize a capture or suite, including its source identity."""

import subprocess
from datetime import UTC, datetime

from tt_trace.artifacts import load, new_folder, new_run, save

from . import scheduler
from .build import BUILD_RECORD, build_lock, prepare_stack
from .capture import capture, record_failure
from .events import Failure, Preparing, Result, RunStarted, SuiteReport, SuiteStarted
from .provenance import dirty_names, inspect_sources, require_clean, save_patches


def now():
    return datetime.now(UTC).isoformat(timespec="seconds")


def run_job(output, profiles, notify, cancelled, *, allow_dirty=False, suite=None):
    tt = profiles[0].backend == "ttsim"
    repos, patches = inspect_sources(tt, output, preview=True)
    if "error" in repos["workbench"]:
        raise ValueError(repos["workbench"]["error"])
    missing = [info["error"] for info in repos.values() if "error" in info]
    repos = {name: info for name, info in repos.items() if "error" not in info}
    require_clean(repos, allow_dirty)
    workers = scheduler.worker_count(profiles, suite.get("workers", "auto") if suite else 1)
    provenance = {
        "repositories": repos,
        "dirty": bool(dirty_names(repos)),
        "allow_dirty": allow_dirty,
        "workers": workers,
        "started_at": now(),
    }
    # A rejected request can save its diagnostic without waiting on a live TT job.
    with build_lock(tt and not missing):
        if suite:
            folder = new_folder(output, "suites", suite.get("name") or "suite")
            save(
                folder / "configuration.json", {**suite, "profiles": [p.preset() for p in profiles]}
            )
            state = {
                "version": 1,
                "suite_id": folder.name,
                "name": suite.get("name"),
                "description": suite.get("description"),
                "baseline": suite.get("baseline"),
                "retry_of": suite.get("retry_of"),
                "status": "running",
                "provenance": provenance,
                "models": {p.experiment: {"status": "queued"} for p in profiles},
            }
            save(folder / "suite.json", state)
            notify(SuiteStarted(folder, workers, tuple(state["models"])))
        else:
            first = profiles[0]
            folder = new_run(output, first.experiment, first.backend)
            notify(Preparing(folder))
        try:
            save_patches(folder, patches)
            if cancelled():
                raise KeyboardInterrupt
            if missing:
                raise ValueError(
                    "Missing TT sources. Run python3 scripts/bootstrap.py. " + "; ".join(missing)
                )
            provenance.update(prepare_stack(folder, profiles, repos, notify, cancelled))
            if tt and inspect_sources(tt, output)[0] != repos:
                raise ValueError("Sources changed during setup. Start a new run.")
            if provenance["runtime"] == "source":
                save(BUILD_RECORD, load(folder / "build.json"))
            if cancelled():
                raise KeyboardInterrupt
            if suite:
                code = scheduler.schedule(
                    output,
                    folder,
                    profiles,
                    notify,
                    cancelled,
                    state,
                    suite.get("fail_fast", False),
                )
            else:
                code = capture(output, first, notify, cancelled, run=folder, provenance=provenance)
        except (
            OSError,
            RuntimeError,
            ValueError,
            subprocess.SubprocessError,
            KeyboardInterrupt,
        ) as exc:
            code = 130 if isinstance(exc, KeyboardInterrupt) else 1
            error = str(exc) or "Capture cancelled"
            notify(Failure(error))
            if suite:
                state["error"] = error
                for entry in state["models"].values():
                    if entry["status"] in ("queued", "running"):
                        entry.update(status="cancelled" if code == 130 else "skipped")
            elif not (folder / "manifest.json").exists():
                record_failure(folder, first, provenance, error, cancelled=code == 130)
                notify(RunStarted(folder))
        try:
            changed = not missing and repos != inspect_sources(tt, output)[0]
        except (OSError, ValueError):
            changed = True
        if changed:
            notify(Failure("Sources changed during profiling; results may be inconsistent."))
            for path in (
                folder.glob("models/*/manifest.json") if suite else [folder / "manifest.json"]
            ):
                if path.is_file():
                    save(path, {**load(path), "source_changed": True})
            if code != 130:
                code = 1
        result = Result(folder, code)
        if suite:
            state.update(status=result.status, ended_at=now(), source_changed=changed)
            save(folder / "suite.json", state)
            notify(SuiteReport(folder, result.status))
        return result
