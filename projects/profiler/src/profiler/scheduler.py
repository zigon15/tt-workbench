"""Schedule independent model captures within CPU and memory limits."""

import math
import os
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import replace
from pathlib import Path

from tt_experiments import MODELS
from tt_trace.archive import disk_usage
from tt_trace.artifacts import append, load, new_run, run_id, save

from . import resources
from .capture import CAPTURE_ERRORS, capture
from .config import ADAPTIVE_WORKERS, DEFAULT_RAM_TARGET, DEFAULT_WORKERS
from .events import STATUS, Failure, ModelStatus, Resources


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
    if profile.backward == "none":
        return policy.inference_gib(
            size=profile.size,
            precision=profile.precision,
            noc=profile.noc,
            options=profile.optimizations,
        )
    if profile.backward == "native" and policy.native_training_gib:
        return policy.native_training_gib
    return policy.memory_gib


def inference_priority(profile):
    """Start slow constant preparation early, then larger workloads. Ties stay in order."""
    if profile.backward != "none":
        return (False, 0)
    options = profile.optimizations
    slow = options.get("const_eval_cpu") is False or options.get("const_eval") is False
    shape = MODELS[profile.experiment].input_shape(profile.size, training=False)
    return slow, math.prod(shape) * (profile.warmup + profile.steps)


def worker_count(profiles, requested, *, adaptive=False):
    if profiles and profiles[0].frontend == "crank":
        # The native binary cache writes directly to its final path.
        return 1
    if requested == "auto":
        cap = ADAPTIVE_WORKERS if adaptive else DEFAULT_WORKERS
        requested = min(cap, max(1, len(os.sched_getaffinity(0)) // 2))
    return min(requested, max(1, sum(not serial_training(p) for p in profiles)))


def work_queue(profiles, workers, budget):
    """Use the same launch order and RAM costs for forecasts and execution."""
    pending = list(profiles)
    if workers > 1 and pending and pending[0].backend == "ttsim":
        pending.sort(key=inference_priority, reverse=True)
    costs = {p.key: budget if serial_training(p) else reservation(p) for p in pending}
    return pending, costs


def next_profile(pending, costs, budget, running):
    # An oversized capture can start alone, so a small host can still make progress.
    used = sum(costs[key] for key in running)
    return next((p for p in pending if not used or costs[p.key] <= budget - used), None)


def estimate_seconds(profiles, workers, budget, durations, *, running=None):
    """Advance to each estimated completion and fill the released slots and RAM."""
    pending, costs = work_queue(profiles, workers, budget)
    finish = dict(running or {})
    pending = [p for p in pending if p.key not in finish]
    elapsed = 0
    while pending or finish:
        while pending and len(finish) < workers:
            p = next_profile(pending, costs, budget, finish)
            if p is None:
                break
            pending.remove(p)
            finish[p.key] = elapsed + durations[p.key]
        elapsed = min(finish.values())
        finish = {k: end for k, end in finish.items() if end > elapsed}
    return round(elapsed)


def schedule(output, folder, profiles, notify, cancelled, state, fail_fast, tracy, *, pause=None):
    jobs = state["models"]
    provenance = state["provenance"]
    active = {}
    slots = list(range(provenance["workers"]))
    budget = provenance.get("memory_budget_gib") or memory_budget()
    pending, costs = work_queue(profiles, len(slots), budget)
    controller = None
    if provenance.get("adaptive_workers"):
        peaks = resources.historical_peaks(output, profiles, provenance)
        controller = resources.Admission(
            provenance.get("ram_target", DEFAULT_RAM_TARGET),
            len(slots),
            budget,
            {p.key: reservation(p) for p in profiles},
            {p.key for p in profiles if serial_training(p)},
            peaks,
        )
        start_time = time.monotonic()
    stop = False

    def stopped(name):
        return cancelled(name) or (folder / f"cancel-{name}").exists()

    def worker(profile, slot, run):
        name = profile.key
        info = {
            **provenance,
            "suite_id": state["suite_id"],
            "slot": slot,
            "reservation_gib": costs[name],
            "attempt": jobs[name].get("attempt", 1),
        }
        if controller:
            count, peak = peaks[name]
            info.update(history_samples=count, historical_peak_bytes=peak or None)
        return capture(
            profile,
            lambda event: notify(replace(event, model=name)),
            lambda: stopped(name),
            run=run,
            provenance=info,
            tracy=tracy,
            **({"pause": pause} if pause else {}),
        )

    def update(name, status, **data):
        data["reservation_gib"] = costs[name]
        jobs[name].update(status=status, **data)
        save(folder / "suite.json", state)
        notify(ModelStatus(model=name, status=status, **data))

    def launch(p):
        pending.remove(p)
        if stopped(p.key):
            update(p.key, "cancelled")
            return False
        slot = slots.pop(0)
        run = new_run(output, p.key, p.backend, suite=folder)
        update(p.key, "running", run_id=run_id(run))
        active[pool.submit(worker, p, slot, run)] = (p, slot, run, time.monotonic())
        return True

    def publish(sample, now):
        sample.update(
            elapsed_s=round(now - start_time, 3),
            suite=state["suite_id"],
            attempt=folder.name,
            active=len(active),
            queued=len(pending),
            running={p.key: round(now - start, 3) for p, _, _, start in active.values()},
        )
        state["resources"] = sample
        append(folder / "resources.jsonl", sample)
        notify(Resources(sample))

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
            if pending and pause and pause():
                for p in pending:
                    update(p.key, "skipped")
                pending.clear()
            if controller:
                now = time.monotonic()
                if now >= controller.next_sample:
                    running = {
                        p.key: resources.private_bytes(run, now) for p, _, run, _ in active.values()
                    }
                    batch, sample = controller.decide(pending, running, now, resources.sample())
                    sample["started"] = []
                    for p in batch:
                        if cancelled() or (pause and pause()):
                            break
                        if launch(p):
                            sample["started"].append(p.key)
                    publish(sample, time.monotonic())
            else:
                while pending and slots:
                    if cancelled() or (pause and pause()):
                        break
                    p = next_profile(pending, costs, budget, (x[0].key for x in active.values()))
                    if not p:
                        break
                    launch(p)
            timeout = 0.25
            if controller:
                timeout = min(timeout, max(0, controller.next_sample - time.monotonic()))
            if not active:
                if pending:
                    time.sleep(timeout)
                continue
            for future in wait(active, return_when=FIRST_COMPLETED, timeout=timeout).done:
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
                        if meta.get("execution_sha256") and meta.get("stage") == "report":
                            jobs[p.key]["report_pending"] = True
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
    if controller and "resources" in state:
        now = time.monotonic()
        _, final = controller.decide([], {}, now, resources.sample())
        publish({**final, "reason": "Queue drained"}, now)
    statuses = {entry["status"] for entry in jobs.values()}
    if cancelled():
        return 130
    if statuses - {"passed", "mismatch"}:
        return 1
    return 2 if "mismatch" in statuses else 0
