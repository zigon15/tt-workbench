"""Linux memory samples and admission decisions for opt-in adaptive suites."""

from collections import deque
from dataclasses import dataclass
from pathlib import Path

from tt_experiments import MODELS
from tt_trace.artifacts import load, model_path
from tt_trace.ranking import fingerprint

from .config import DEFAULT_WORKERS
from .provenance import digest

GIB = 2**30
MIN_FREE = 4 * GIB
STABLE_SECONDS = 15
COOLDOWN = 20


@dataclass(frozen=True)
class Sample:
    total: int
    available: int
    swap: int
    stalled: bool
    cpu: tuple[int, int] | None
    source: str = "host"
    limits: tuple[tuple[int, int], ...] = ()

    @property
    def used(self):
        return self.total - self.available

    @property
    def capacity(self):
        total = min([self.total, *(size for size, _ in self.limits)])
        return total - max(MIN_FREE, total // 10)

    def headroom(self, percent):
        """Enforce each limit against its own usage, including parent cgroups."""
        return min(
            free - max(MIN_FREE, total * (100 - percent) // 100)
            for total, free in ((self.total, self.available), *self.limits)
        )


def _pressure(path):
    try:
        # Linux PSI: percentage of time tasks stalled on memory over the last 10s.
        for line in path.read_text().splitlines():
            kind, average, *_ = line.split()
            if float(average.split("=")[1]) >= (1 if kind == "some" else 0.1):
                return True
    except (OSError, IndexError, ValueError):
        pass
    return False


def _cpu(proc):
    try:
        ticks = list(map(int, (proc / "stat").read_text().splitlines()[0].split()[1:9]))
        return sum(ticks), ticks[3] + ticks[4]
    except (OSError, IndexError, ValueError):
        return None


def sample(proc=Path("/proc"), root=Path("/sys/fs/cgroup")):
    """Observe host headroom and all finite cgroup v2 ancestor limits."""
    try:
        memory = {
            row[0]: int(row[1]) * 1024
            for line in (proc / "meminfo").read_text().splitlines()
            if (row := line.split()) and row[0] in ("MemTotal:", "MemAvailable:")
        }
        total, available = memory["MemTotal:"], memory["MemAvailable:"]
        swap = {
            row[0]: int(row[1])
            for line in (proc / "vmstat").read_text().splitlines()
            if (row := line.split()) and row[0] in ("pswpin", "pswpout")
        }
        pages = swap["pswpin"] + swap["pswpout"]
        stalled = _pressure(proc / "pressure/memory")
        limits = [(total, available)]
        if (root / "cgroup.controllers").exists():
            relative = next(
                line[3:].lstrip("/")
                for line in (proc / "self/cgroup").read_text().splitlines()
                if line.startswith("0::")
            )
            if ".." in Path(relative).parts:
                return None
            group = root / relative
            while True:
                caps = []
                for name in ("memory.max", "memory.high"):
                    path = group / name
                    if path.is_file() and (limit := path.read_text().strip()) != "max":
                        caps.append(int(limit))
                if caps:
                    capacity = min(caps)
                    free = max(0, capacity - int((group / "memory.current").read_text()))
                    limits.append((capacity, free))
                stalled |= _pressure(group / "memory.pressure")
                if group == root:
                    break
                group = group.parent
        if any(not 0 <= free <= capacity or capacity <= 0 for capacity, free in limits):
            return None
        tightest = min(limits, key=lambda pair: pair[1] - max(MIN_FREE, pair[0] // 10))
        source = "host" if tightest == limits[0] else "cgroup"
        limits.remove(tightest)
        return Sample(*tightest, pages, stalled, _cpu(proc), source, tuple(limits))
    except (OSError, ValueError, IndexError, KeyError, StopIteration):
        return None


def history(output, *, for_memory=False):
    """Yield source-stable attempts without reading graphs or tensors."""
    for marker in Path(output).glob("suites/*/suite.json"):
        if marker.resolve() != marker.absolute():
            continue
        try:
            state = load(marker)
            if (
                state.get("source_changed")
                or state.get("mixed_revisions")
                or state.get("status") in ("queued", "running")
            ):
                continue
            models = state["models"].items()
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            continue
        for name, current in models:
            if not isinstance(current, dict):
                continue
            # Retain high-water marks across in-place reruns. ETA uses only
            # the current passing attempt, so retries do not skew its median.
            attempts = [current]
            if for_memory and isinstance(current.get("previous"), list):
                attempts.extend(current["previous"])
            seen = set()
            for job in attempts:
                if not isinstance(job, dict) or (not for_memory and job.get("status") != "passed"):
                    continue
                if state.get("original_source_changed") and "rerun_id" not in job:
                    continue
                try:
                    file = model_path(marker.parent, name, job) / "manifest.json"
                    if file in seen or file.resolve() != file.absolute():
                        continue
                    seen.add(file)
                    meta = load(file)
                except (OSError, ValueError, TypeError):
                    continue
                if isinstance(meta, dict) and not meta.get("source_changed"):
                    yield meta, job


def _key(data, build, model):
    return fingerprint(
        [
            build,
            model,
            data.get("execution", "compiled"),
            *(
                data.get(k)
                for k in (
                    "experiment",
                    "backend",
                    "size",
                    "precision",
                    "backward",
                    "tt_mode",
                    "optimizations",
                    "noc",
                    "device_timing",
                    "profiler_program_support_count",
                    "jit_diagnostics",
                    "probe_relu",
                    "probe_batchnorm",
                    "kernel_cache",
                    "warmup_steps",
                    "measured_steps",
                )
            ),
        ]
    )


def _passed(meta, job):
    if (
        job.get("status") != "passed"
        or meta.get("status") != "completed"
        or meta.get("numeric_pass") is not True
        or meta.get("cancelled")
    ):
        return False
    if meta["backend"] == "cpu":
        return True
    return (
        bool(meta.get("provenance", {}).get("build_id"))
        and meta.get("fallbacks") == []
        and (meta.get("backward") == "none" or meta.get("training_quality") == "pass")
    )


def historical_peaks(output, profiles, provenance):
    """Do not borrow memory from a single low observation or a different build."""
    models = {p.experiment for p in profiles}
    sources = {name: digest(MODELS[name].source) for name in models}
    keys = {
        p.key: _key(
            {**vars(p), "warmup_steps": p.warmup, "measured_steps": p.steps},
            provenance.get("build_id"),
            sources[p.experiment],
        )
        for p in profiles
    }
    peaks = {key: (0, 0) for key in keys.values()}
    for meta, job in history(output, for_memory=True):
        peak = meta.get("peak_host_rss_bytes")
        if meta.get("experiment") not in models or type(peak) is not int or peak <= 0:
            continue
        try:
            key = _key(meta, meta.get("provenance", {}).get("build_id"), meta.get("model_sha256"))
        except (AttributeError, ValueError, TypeError):
            continue
        if key in peaks:
            # An incomplete attempt can raise the high-water mark, never lower it.
            count, high = peaks[key]
            peaks[key] = (count + int(_passed(meta, job)), max(high, peak))
    return {name: peaks[key] for name, key in keys.items()}


def private_bytes(run, now):
    """Credit only recent anonymous RSS already counted in the live sample."""
    try:
        reading = load(run / "logs/worker-memory.json")
        value = reading["anonymous_bytes"]
        if type(value) is int and value > 0 and 0 <= now - reading["sampled_at"] <= 2.5:
            return value
    except (OSError, KeyError, TypeError, ValueError):
        pass
    return 0


class Admission:
    """One controller per suite. Static reservations themselves never change."""

    def __init__(self, target, workers, budget, costs, exclusive, peaks):
        self.target = target
        self.workers = workers
        self.budget = budget * GIB
        self.costs = costs
        self.exclusive = exclusive
        self.peaks = peaks
        self.recent = deque(maxlen=STABLE_SECONDS + 1)
        self.last = None
        self.next_sample = 0
        self.next_launch = 0
        self.initial = True
        self.initial_slots = 1
        self.max_active = 0
        self.max_used = 0

    def expected(self, key, *, running=False):
        count, peak = self.peaks.get(key, (0, 0))
        padded = peak + max(peak // 10, GIB // 2) if peak else 0
        if running and count >= 2:
            return padded
        return max(padded, self.costs[key] * GIB)

    def decide(self, pending, running, now, reading):
        """Return the next batch and a record explaining why it can start."""
        previous = self.last
        self.last = reading
        self.next_sample = now + 1
        self.max_active = max(self.max_active, len(running))
        data = {"workers": self.workers, "ram_target": self.target}
        allowed = []

        def result(reason):
            data.update(
                reason=reason,
                started=[p.key for p in allowed],
                active=len(running) + len(allowed),
                queued=len(pending) - len(allowed),
            )
            self.max_active = max(self.max_active, data["active"])
            data["peak_workers"] = self.max_active
            if allowed:
                self.next_launch = now + COOLDOWN
                self.recent.clear()
                self.initial = False
            return allowed, data

        if reading is None:
            self.recent.clear()
            if running:
                return result("Waiting for memory telemetry")
            if pending:
                allowed.append(pending[0])
            return result("Telemetry unavailable; single worker")

        self.max_used = max(self.max_used, reading.used)
        swapping = previous is not None and reading.swap > previous.swap
        data.update(
            total_bytes=reading.total,
            available_bytes=reading.available,
            used_bytes=reading.used,
            peak_used_bytes=self.max_used,
            source=reading.source,
            swapping=swapping,
            pressure=reading.stalled,
        )
        if previous and previous.cpu and reading.cpu:
            delta = reading.cpu[0] - previous.cpu[0]
            idle = reading.cpu[1] - previous.cpu[1]
            if 0 <= idle <= delta and delta:
                data["cpu_pct"] = round(100 * (1 - idle / delta), 1)
        # Serial verification keeps the declared order even if a smaller
        # workload further down the queue would currently fit.
        candidates = pending[:1] if self.workers == 1 else pending
        if (
            candidates
            and not running
            and all(self.expected(p.key) > reading.capacity for p in candidates)
        ):
            raise ValueError("No queued workload fits the adaptive RAM safety margin")
        if reading.stalled or swapping or reading.headroom(90) <= 0:
            self.recent.clear()
            return result(
                "Swap activity"
                if swapping
                else "Memory pressure"
                if reading.stalled
                else "RAM safety margin"
            )
        if self.recent and now - self.recent[-1][0] > 2.5:
            self.recent.clear()
        self.recent.append((now, reading.available))
        if not pending or len(running) >= self.workers:
            return result("Queue empty" if not pending else "Worker limit")
        if self.exclusive.intersection(running):
            return result("Exclusive training")

        # MemAvailable already excludes resident pages. Reserve only the
        # remaining growth, retaining the full estimate for missing samples.
        growth = sum(
            max(0, self.expected(key, running=resident > 0) - resident)
            for key, resident in running.items()
        )
        room = reading.headroom(90) - growth
        target = reading.headroom(self.target) - growth
        data["growth_bytes"] = growth
        if running and target <= 0:
            return result("RAM target")
        refill = len(running) < self.initial_slots and any(
            p.key not in self.exclusive and self.expected(p.key) <= min(target, room)
            for p in pending
        )
        if running and not refill:
            delay = max(0, self.next_launch - now, self.recent[0][0] + STABLE_SECONDS - now)
            data["wait_s"] = round(delay, 1)
            if delay or max(v for _, v in self.recent) - min(v for _, v in self.recent) > GIB // 2:
                return result("Waiting for stable RAM")

        # Initial admission uses the static budget and the softer RAM target.
        # After startup, allow just one addition within the hard safety margin.
        limit = min(self.budget, target, room) if self.initial or refill else room
        slots = min(DEFAULT_WORKERS, self.workers - len(running)) if self.initial else 1
        for p in candidates:
            if p.key in self.exclusive:
                if not running and not allowed and self.expected(p.key) <= room:
                    allowed.append(p)
                    return result("Starting exclusive training")
                continue
            cost = self.expected(p.key)
            if cost <= limit or (not running and not allowed and cost <= room):
                allowed.append(p)
                limit -= cost
                if len(allowed) == slots:
                    break
        if allowed:
            if self.initial:
                self.initial_slots = len(allowed)
            return result("Initial reservations" if self.initial else "Starting one worker")
        return result("Waiting for headroom")
