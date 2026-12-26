"""One coordinator for desktop and headless jobs. Workers own only their captures."""

import hashlib
import json
import os
import subprocess
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import UTC, datetime
from pathlib import Path

from tt_experiments import BENCHMARKS
from tt_trace.artifacts import OUTPUT, WORKSPACE, load, new_folder, new_run, run_id, save

from .capture import capture
from .config import preset, resolve
from .provenance import (
    BUILD_RECORD,
    STACK_SCRIPT,
    build_lock,
    dirty_names,
    ensure_stack,
    inspect_sources,
    require_clean,
    run_stage,
    save_sources,
)
from .runner import simulator_env, tool


def resolve_suite_config(output, data):
    if not isinstance(data, dict) or type(data.get("version")) is not int or data["version"] != 1:
        raise ValueError("Expected a version 1 suite")
    unknown = data.keys() - {
        "version",
        "profiles",
        "workers",
        "fail_fast",
        "name",
        "description",
        "baseline",
        "retry_of",
    }
    if unknown:
        raise ValueError(f"Unknown suite fields: {', '.join(sorted(unknown))}")
    if not isinstance(data.get("profiles"), list) or not data["profiles"]:
        raise ValueError("Select at least one model")
    for key in ("name", "description", "baseline", "retry_of"):
        if key in data and not isinstance(data[key], str):
            raise ValueError(f"Invalid suite {key}")
    if type(data.get("fail_fast", False)) is not bool:
        raise ValueError("Invalid fail_fast")
    n = data.get("workers", "auto")
    if n != "auto" and (type(n) is not int or n < 1):
        raise ValueError("Workers must be auto or a positive integer")
    profiles = [resolve(output, preset(item)) for item in data["profiles"]]
    names = {p.experiment for p in profiles}
    if len(profiles) != len(names) or names - BENCHMARKS.keys():
        raise ValueError("Choose each benchmark model at most once")
    if len({(p.backend, p.tt_python) for p in profiles}) != 1:
        raise ValueError("Suite models must share the same backend and interpreter")
    return profiles


def memory_budget():
    available = []
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                available.append(int(line.split()[1]) / 1024**2)
        cg = Path("/sys/fs/cgroup")
        limit = (cg / "memory.max").read_text().strip()
        if limit != "max":
            available.append((int(limit) - int((cg / "memory.current").read_text())) / 1024**3)
    except (OSError, ValueError):
        pass
    return max(1, min(available, default=4) - 1)


def reservation(profile):
    # Conservative GiB estimates for dispatch tracing, compilation and tensor copies.
    base = {"resnet18": 6, "alexnet": 9}.get(profile.experiment, 3)
    return base if profile.backend == "ttsim" else max(1, base // 2)


def worker_count(profiles, requested):
    if requested == "auto":
        requested = min(2, max(1, len(os.sched_getaffinity(0)) // 2))
    return min(requested, len(profiles))


def prepare_stack(folder, profiles, repos, notify, cancelled):
    first = profiles[0]
    if first.backend == "cpu":
        return {"runtime": "cpu"}
    record = ensure_stack(folder, repos, first.tt_python, notify, cancelled)
    if not all(tool(name) for name in ("capture", "csvexport")):
        run_stage(
            folder, ["bash", "scripts/build_tracy.sh"], "Building Tracy tools", notify, cancelled
        )
    identity = hashlib.sha256(json.dumps(record, sort_keys=True).encode()).hexdigest()
    env = os.environ.copy()
    if record["runtime"] == "source":
        command = ["bash", STACK_SCRIPT, "check", folder]
        env.update(
            TMPDIR=str(folder / "logs"),
            PJRT_DEVICE="TT",
            TT_METAL_CACHE=str(OUTPUT / "cache/profiles" / identity / "smoke"),
        )
        plugin = record["artifacts"]["pjrt_plugin_tt.so"]
    else:
        simulator_env(env, folder, first.tt_python)
        command = [first.tt_python, WORKSPACE / "scripts/smoke.py"]
        plugin = record["plugin_sha256"]
    run_stage(folder, command, "Checking Blackhole simulator", notify, cancelled, env)
    save(folder / "build.json", record)
    return {
        "runtime": record["runtime"],
        "build_id": identity,
        "plugin_sha256": plugin,
        "artifacts": record.get("artifacts", {}),
    }


def smoke_test(output, python, allow_dirty, notify):
    profile = resolve(output, {"backend": "ttsim", "tt_python": python})
    with build_lock(True):
        repos, _ = inspect_sources(True, output)
        require_clean(repos, allow_dirty)
        folder = OUTPUT / "cache/smoke"
        (folder / "logs").mkdir(parents=True, exist_ok=True)
        (folder / "logs/container.id").unlink(missing_ok=True)
        info = prepare_stack(folder, [profile], repos, notify, lambda: False)
        if inspect_sources(True, output)[0] != repos:
            raise ValueError("Sources changed during smoke test")
        if info["runtime"] == "source":
            save(BUILD_RECORD, load(folder / "build.json"))
        notify(
            "progress",
            message=f"Blackhole addition passed · {info['runtime']} · {info['build_id'][:12]}",
        )
    return 0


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
    workers = worker_count(profiles, suite.get("workers", "auto") if suite else 1)
    provenance = {
        "repositories": repos,
        "dirty": bool(dirty_names(repos)),
        "allow_dirty": allow_dirty,
        "workers": workers,
        "started_at": now(),
    }
    interpreter = profiles[0].tt_python
    missing_interpreter = tt and interpreter is not None and not interpreter.is_file()
    # A rejected request can save its diagnostic without waiting on a live TT job.
    with build_lock(tt and not missing and not missing_interpreter):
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
            notify("suite", path=str(folder), workers=workers, models=list(state["models"]))
        else:
            first = profiles[0]
            folder = new_run(output, first.experiment, first.backend)
            notify("preparing", path=str(folder))
        save_sources(folder, provenance, patches)
        try:
            if missing_interpreter:
                raise ValueError(f"No TT interpreter at {interpreter}")
            if missing:
                raise ValueError(
                    "Missing TT sources. Run python3 scripts/bootstrap.py. " + "; ".join(missing)
                )
            provenance.update(prepare_stack(folder, profiles, repos, notify, cancelled))
            save(folder / "provenance.json", provenance)
            if tt and inspect_sources(tt, output)[0] != repos:
                raise ValueError("Sources changed during setup. Start a new run.")
            if provenance["runtime"] == "source":
                save(BUILD_RECORD, load(folder / "build.json"))
            if cancelled():
                raise KeyboardInterrupt
            if suite:
                code = schedule(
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
            notify("error", message=error)
            if suite:
                state["error"] = error
                for entry in state["models"].values():
                    if entry["status"] in ("queued", "running"):
                        entry.update(status="cancelled" if code == 130 else "skipped")
            elif (
                code != 130
                and "runtime" not in provenance
                and not (folder / "manifest.json").exists()
            ):
                capture(
                    output,
                    first,
                    notify,
                    cancelled,
                    run=folder,
                    provenance=provenance,
                    setup_error=error,
                )
        try:
            changed = not missing and repos != inspect_sources(tt, output)[0]
        except (OSError, ValueError):
            changed = True
        if changed:
            notify(
                "error", message="Sources changed during profiling; results may be inconsistent."
            )
            for path in (
                folder.glob("models/*/manifest.json") if suite else [folder / "manifest.json"]
            ):
                if path.is_file():
                    save(path, {**load(path), "source_changed": True})
            if code != 130:
                code = 1
        if suite:
            status = {0: "completed", 1: "failed", 2: "mismatch", 130: "cancelled"}[code]
            state.update(status=status, ended_at=now(), source_changed=changed)
            save(folder / "suite.json", state)
            save(folder / "results.json", state["models"])
            notify("suite_report", path=str(folder), status=status)
        return code


def schedule(output, folder, profiles, notify, cancelled, state, fail_fast):
    jobs = state["models"]
    provenance = state["provenance"]
    pending = list(profiles)
    active = {}
    slots = list(range(provenance["workers"]))
    budget = memory_budget()
    stop = False

    def worker(profile, slot, run):
        name = profile.experiment
        info = {**provenance, "suite_id": folder.name, "slot": slot}
        save(run / "provenance.json", info)
        return capture(
            output,
            profile,
            lambda event, **kw: notify(event, model=name, **kw),
            lambda: cancelled() or cancelled(name),
            run=run,
            provenance=info,
        )

    def update(name, status, **data):
        jobs[name].update(status=status, **data)
        save(folder / "suite.json", state)
        notify("model", model=name, status=status, **data)

    with ThreadPoolExecutor(max_workers=len(slots)) as pool:
        while active or pending:
            if stop or cancelled():
                for p in pending:
                    update(p.experiment, "cancelled" if cancelled() else "skipped")
                pending.clear()
            while pending and slots:
                available = budget - sum(reservation(x[0]) for x in active.values())
                p = next((x for x in pending if not active or reservation(x) <= available), None)
                if not p:
                    break
                pending.remove(p)
                if cancelled(p.experiment):
                    update(p.experiment, "cancelled")
                    continue
                slot = slots.pop(0)
                run = new_run(output, p.experiment, p.backend, suite=folder)
                update(p.experiment, "running", run_id=run_id(run))
                active[pool.submit(worker, p, slot, run)] = (p, slot, run, time.monotonic())
            if not active:
                break
            for future in wait(active, return_when=FIRST_COMPLETED, timeout=0.25).done:
                p, slot, run, start = active.pop(future)
                slots.append(slot)
                data = {"elapsed_s": round(time.monotonic() - start, 3)}
                try:
                    code = future.result()
                    meta = load(run / "manifest.json")
                    data.update(
                        {k: meta.get(k) for k in ("error", "numeric_pass", "benchmark", "events")}
                    )
                except (
                    OSError,
                    ValueError,
                    KeyError,
                    RuntimeError,
                    subprocess.SubprocessError,
                    EOFError,
                    KeyboardInterrupt,
                ) as exc:
                    code = 1
                    data["error"] = str(exc)
                    notify("error", model=p.experiment, message=str(exc))
                status = {0: "passed", 1: "failed", 2: "mismatch", 130: "cancelled"}[code]
                update(p.experiment, status, **data)
                stop |= bool(code and fail_fast)
    statuses = {entry["status"] for entry in jobs.values()}
    if cancelled():
        return 130
    if statuses - {"passed", "mismatch"}:
        return 1
    return 2 if "mismatch" in statuses else 0
