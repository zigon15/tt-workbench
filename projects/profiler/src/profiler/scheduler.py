"""Schedule independent model captures within CPU and memory limits."""

import math
import os
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import replace
from pathlib import Path

from tt_experiments import MODELS
from tt_trace.archive import disk_usage
from tt_trace.artifacts import load, new_run, run_id, save

from .capture import CAPTURE_ERRORS, capture
from .config import DEFAULT_WORKERS
from .events import STATUS, Failure, ModelStatus


def request_cancel(folder, models):
    """Send a per-model cancellation to the active batch, including in-place reruns."""
    batches = [folder / "suite.json", *(folder / "reruns").glob("*/suite.json")]
    active = []
    for file in batches:
        if file.resolve() != file:
            continue
        state = load(file)
        if state.get("status") == "running":
            active.append((file.parent, state["models"]))
    if len(active) != 1:
        raise ValueError("Expected one active suite or rerun")
    batch, jobs = active[0]
    for name in models:
        if Path(name).name != name or jobs.get(name, {}).get("status") not in ("queued", "running"):
            raise ValueError(f"Unknown or inactive capture: {name}")
    for name in set(models):
        marker = batch / f"cancel-{name}"
        if not marker.exists():
            marker.touch(exist_ok=False)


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


def serial_training(profile):
    return (
        profile.backend == "ttsim"
        and profile.backward != "none"
        and MODELS[profile.experiment].policy.serial_training
    )


def reservation(profile):
    # Conservative GiB estimates for dispatch tracing, compilation and tensor copies.
    policy = MODELS[profile.experiment].policy
    if profile.backend != "ttsim":
        return max(1, policy.memory_gib // 2)
    if profile.optimizations.get("const_eval_cpu") is False and policy.device_constants_gib:
        return policy.device_constants_gib
    return policy.memory_gib


def inference_priority(profile):
    """Start slow constant preparation early, then larger workloads. Ties stay in order."""
    if profile.backward != "none":
        return (False, 0)
    options = profile.optimizations
    slow = options.get("const_eval_cpu") is False or options.get("const_eval") is False
    shape = MODELS[profile.experiment].input_shape(profile.size, training=False)
    return slow, math.prod(shape) * (profile.warmup + profile.steps)


def worker_count(profiles, requested):
    if requested == "auto":
        requested = min(DEFAULT_WORKERS, max(1, len(os.sched_getaffinity(0)) // 2))
    return min(requested, max(1, sum(not serial_training(p) for p in profiles)))


def schedule(output, folder, profiles, notify, cancelled, state, fail_fast, tracy, *, pause=None):
    jobs = state["models"]
    provenance = state["provenance"]
    pending = list(profiles)
    active = {}
    slots = list(range(provenance["workers"]))
    budget = memory_budget()
    # An exclusive training capture occupies the entire budget in a mixed suite.
    costs = {p.key: budget if serial_training(p) else reservation(p) for p in profiles}
    if len(slots) > 1 and profiles[0].backend == "ttsim":
        pending.sort(key=inference_priority, reverse=True)
    stop = False

    def stopped(name):
        return cancelled(name) or (folder / f"cancel-{name}").exists()

    def worker(profile, slot, run):
        name = profile.key
        info = {
            **provenance,
            "suite_id": state["suite_id"],
            "slot": slot,
            "attempt": jobs[name].get("attempt", 1),
        }
        return capture(
            profile,
            lambda event: notify(replace(event, model=name)),
            lambda: stopped(name),
            run=run,
            provenance=info,
            tracy=tracy,
        )

    def update(name, status, **data):
        jobs[name].update(status=status, **data)
        save(folder / "suite.json", state)
        notify(ModelStatus(model=name, status=status, **data))

    with ThreadPoolExecutor(max_workers=len(slots)) as pool:
        while active or pending:
            for p in pending.copy():
                if stopped(p.key):
                    pending.remove(p)
                    update(p.key, "cancelled")
            if stop or cancelled():
                for p in pending:
                    update(p.key, "cancelled" if cancelled() else "skipped")
                pending.clear()
            while pending and slots:
                if pause and pause():
                    for p in pending:
                        update(p.key, "skipped")
                    pending.clear()
                    break
                available = budget - sum(costs[x[0].key] for x in active.values())
                p = next((x for x in pending if not active or costs[x.key] <= available), None)
                if not p:
                    break
                pending.remove(p)
                if stopped(p.key):
                    update(p.key, "cancelled")
                    continue
                slot = slots.pop(0)
                run = new_run(output, p.key, p.backend, suite=folder)
                update(p.key, "running", run_id=run_id(run))
                active[pool.submit(worker, p, slot, run)] = (p, slot, run, time.monotonic())
            if not active:
                break
            for future in wait(active, return_when=FIRST_COMPLETED, timeout=0.25).done:
                p, slot, run, start = active.pop(future)
                slots.append(slot)
                data = {"elapsed_s": round(time.monotonic() - start, 3)}
                try:
                    code = future.result()
                    if (run / "manifest.json").is_file():
                        meta = load(run / "manifest.json")
                        for key in ("compilation", "peak_host_rss_bytes", "error"):
                            if key in meta:
                                data[key] = meta[key]
                except CAPTURE_ERRORS as exc:
                    code = 130 if isinstance(exc, KeyboardInterrupt) else 1
                    data["error"] = "Capture cancelled" if code == 130 else str(exc)
                    notify(Failure(data["error"], model=p.key))
                status = STATUS[code] if code else "passed"
                try:
                    jobs[p.key]["bytes"] = disk_usage(run)
                except OSError:
                    pass
                update(p.key, status, **data)
                stop |= bool(code and fail_fast)
    statuses = {entry["status"] for entry in jobs.values()}
    if cancelled():
        return 130
    if statuses - {"passed", "mismatch"}:
        return 1
    return 2 if "mismatch" in statuses else 0
