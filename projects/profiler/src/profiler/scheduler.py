"""Schedule independent model captures within CPU and memory limits."""

import os
import subprocess
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import replace
from pathlib import Path

from tt_experiments import BENCHMARKS
from tt_trace.artifacts import load, new_run, run_id, save

from .capture import capture
from .events import STATUS, Failure, ModelStatus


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
    base = BENCHMARKS[profile.experiment].policy.memory_gib
    return base if profile.backend == "ttsim" else max(1, base // 2)


def worker_count(profiles, requested):
    if requested == "auto":
        requested = min(2, max(1, len(os.sched_getaffinity(0)) // 2))
    return min(requested, len(profiles))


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
        return capture(
            output,
            profile,
            lambda event: notify(replace(event, model=name)),
            lambda: cancelled() or cancelled(name),
            run=run,
            provenance=info,
        )

    def update(name, status, **data):
        jobs[name].update(status=status, **data)
        save(folder / "suite.json", state)
        notify(ModelStatus(model=name, status=status, **data))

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
                    if code:
                        data["error"] = load(run / "manifest.json").get("error")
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
                    notify(Failure(str(exc), model=p.experiment))
                status = STATUS[code] if code else "passed"
                update(p.experiment, status, **data)
                stop |= bool(code and fail_fast)
    statuses = {entry["status"] for entry in jobs.values()}
    if cancelled():
        return 130
    if statuses - {"passed", "mismatch"}:
        return 1
    return 2 if "mismatch" in statuses else 0
