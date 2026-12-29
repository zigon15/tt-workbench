"""Schedule independent model captures within CPU and memory limits."""

import math
import os
import time
from collections.abc import Callable
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass, replace
from pathlib import Path

from tt_experiments import MODELS
from tt_trace.archive import disk_usage
from tt_trace.artifacts import append, load, new_run, run_id, save

from . import resources
from .capture import CAPTURE_ERRORS, PendingReport, capture
from .config import ADAPTIVE_WORKERS, DEFAULT_RAM_TARGET, DEFAULT_WORKERS, Profile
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
    return estimate_queue(pending, costs, workers, budget, durations, running)


def estimate_queue(pending, costs, workers, budget, durations, running=None, *, report_times=None):
    finish = dict(running or {})
    reporting = {}
    pending = [p for p in pending if p.key not in finish]
    elapsed = 0
    while pending or finish or reporting:
        while pending and len(finish) < workers:
            p = next_profile(pending, costs, budget, (*finish, *reporting))
            if p is None:
                break
            pending.remove(p)
            report = report_times[p.key] if report_times else 0
            finish[p.key] = elapsed + durations[p.key] - report
        elapsed = min((*finish.values(), *reporting.values()))
        reporting = {k: end for k, end in reporting.items() if end > elapsed}
        for key in list(finish):
            if finish[key] <= elapsed:
                del finish[key]
                if report_times:
                    reporting[key] = max(reporting.values(), default=elapsed) + report_times[key]
    return round(elapsed)


@dataclass
class Batch:
    folder: Path
    profiles: tuple
    notify: Callable
    state: dict
    tracy: object


@dataclass(eq=False)
class Work:
    batch: Batch | None
    profile: Profile
    key: str | tuple[str, str]


def combined_queue(groups, workers, budget):
    """Use suite-qualified IDs only inside the queue, never in capture manifests."""
    pending, costs = [], {}
    for name, profiles, batch in groups:
        ordered, reserved = work_queue(profiles, workers, budget)
        for profile in ordered:
            key = profile.key if len(groups) == 1 else (name, profile.key)
            pending.append(Work(batch, profile, key))
            costs[key] = reserved[profile.key]
    if len(groups) > 1:
        pending.sort(
            key=lambda item: (not serial_training(item.profile), inference_priority(item.profile)),
            reverse=True,
        )
    return pending, costs


def schedule(output, folder, profiles, notify, cancelled, state, fail_fast, tracy, *, pause=None):
    batch = Batch(folder, profiles, notify, state, tracy)
    schedule_batches(output, [batch], cancelled, fail_fast, pause=pause)
    return result_code(state, cancelled)


def schedule_batches(output, batches, cancelled, fail_fast=False, *, pause=None):
    """Share slots and RAM across prepared suites while keeping separate journals."""
    first = batches[0]
    folder, profiles, notify, state = first.folder, first.profiles, first.notify, first.state
    provenance = state["provenance"]
    active = {}
    slots = list(range(max(b.state["provenance"]["workers"] for b in batches)))
    worker_cap = len(slots)
    schedule_start = time.monotonic()
    worker_intervals = []
    report_intervals = []
    max_reserved = 0
    first_inference = None
    budget = min(b.state["provenance"].get("memory_budget_gib") or memory_budget() for b in batches)
    pending, costs = combined_queue(
        [(b.folder.name, b.profiles, b) for b in batches], len(slots), budget
    )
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

    def stopped(item):
        name = item.profile.key
        return cancelled(name) or (item.batch.folder / f"cancel-{name}").exists()

    def timed(intervals, operation, *args):
        start = time.monotonic()
        try:
            return operation(*args)
        finally:
            intervals.append((start, time.monotonic()))

    def worker(item, slot, run):
        batch, profile = item.batch, item.profile
        name = profile.key
        info = {
            **batch.state["provenance"],
            "suite_id": batch.state["suite_id"],
            "slot": slot,
            "reservation_gib": costs[item.key],
            "attempt": batch.state["models"][name].get("attempt", 1),
        }
        if controller:
            count, peak = peaks[name]
            info.update(history_samples=count, historical_peak_bytes=peak or None)
        return capture(
            profile,
            lambda event: batch.notify(replace(event, model=name)),
            lambda: stopped(item),
            run=run,
            provenance=info,
            tracy=batch.tracy,
            **({"pause": pause} if pause else {}),
        )

    def update(item, status, **data):
        batch, name = item.batch, item.profile.key
        data["reservation_gib"] = costs[item.key]
        batch.state["models"][name].update(status=status, **data)
        save(batch.folder / "suite.json", batch.state)
        batch.notify(ModelStatus(model=name, status=status, **data))

    def launch(p):
        nonlocal max_reserved
        pending.remove(p)
        if stopped(p):
            update(p, "cancelled")
            return False
        slot = slots.pop(0)
        run = new_run(output, p.profile.key, p.profile.backend, suite=p.batch.folder)
        update(p, "running", run_id=run_id(run))
        start = time.monotonic()
        active[pool.submit(timed, worker_intervals, worker, p, slot, run)] = (p, slot, run, start)
        max_reserved = max(max_reserved, sum(costs[w.key] for w, *_ in active.values()))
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

    # A reporting future stays in active (and charged to the RAM budget)
    # until publication. Only simulation futures own a numbered worker slot.
    with (
        ThreadPoolExecutor(max_workers=len(slots)) as pool,
        ThreadPoolExecutor(max_workers=1, thread_name_prefix="report") as reports,
    ):
        while active or pending:
            for p in pending.copy():
                if stopped(p):
                    pending.remove(p)
                    update(p, "cancelled")
            if stop or cancelled():
                for p in pending:
                    update(p, "cancelled" if cancelled() else "skipped")
                pending.clear()
            if pending and pause and pause():
                for p in pending:
                    update(p, "skipped")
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
                if slot is not None:
                    slots.append(slot)
                job = p.batch.state["models"][p.profile.key]
                data = {"elapsed_s": round(time.monotonic() - start, 3)}
                try:
                    code = future.result()
                    if isinstance(code, PendingReport):
                        future = reports.submit(timed, report_intervals, code.finish)
                        active[future] = (p, None, run, start)
                        continue
                    if (run / "manifest.json").is_file():
                        meta = load(run / "manifest.json")
                        for key in ("compilation", "peak_host_rss_bytes", "error"):
                            if key in meta:
                                data[key] = meta[key]
                        if meta.get("execution_sha256") and meta.get("stage") == "report":
                            job["report_pending"] = True
                except CAPTURE_ERRORS as exc:
                    code = 130 if isinstance(exc, KeyboardInterrupt) else 1
                    data["error"] = "Capture cancelled" if code == 130 else str(exc)
                    p.batch.notify(Failure(data["error"], model=p.profile.key))
                status = STATUS[code] if code else "passed"
                if not code and first_inference is None and p.profile.backward == "none":
                    first_inference = time.monotonic() - schedule_start
                try:
                    job["bytes"] = disk_usage(run)
                except OSError:
                    pass
                update(p, status, **data)
                stop |= bool(code and fail_fast)
    if controller and "resources" in state:
        now = time.monotonic()
        _, final = controller.decide([], {}, now, resources.sample())
        publish({**final, "reason": "Queue drained"}, now)
    elapsed = time.monotonic() - schedule_start
    if not controller and provenance.get("campaign_id"):
        slot_seconds = sum(end - start for start, end in worker_intervals)
        concurrent_reports = any(
            start < report_end and report_start < end
            for report_start, report_end in report_intervals
            for start, end in worker_intervals
        )
        for batch in batches:
            batch.state["scheduling"] = {
                "workers": worker_cap,
                "elapsed_s": elapsed,
                "slot_utilization_pct": 100 * slot_seconds / (elapsed * worker_cap)
                if elapsed
                else None,
                "first_passing_inference_s": first_inference,
                "peak_reserved_gib": max_reserved,
                "memory_budget_gib": budget,
                "async_reports": bool(provenance.get("async_reports")),
                "report_overlap": concurrent_reports,
            }


def result_code(state, cancelled):
    statuses = {entry["status"] for entry in state["models"].values()}
    if cancelled():
        return 130
    if statuses - {"passed", "mismatch"}:
        return 1
    return 2 if "mismatch" in statuses else 0
