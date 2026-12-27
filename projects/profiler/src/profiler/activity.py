"""Per-capture progress and Linux process high-water marks, including inside Podman."""

import resource
import time
from contextlib import contextmanager, suppress
from pathlib import Path
from threading import Event, Thread

from tt_trace.artifacts import load, save

from .events import Activity, Progress

QUIET_SECONDS = 300


def peak_rss():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024


def record_peak(cfg, stage, peak):
    if peak:
        peaks = cfg.setdefault("host_rss_by_stage", {})
        peaks[stage] = peak
        cfg["peak_host_rss_bytes"] = max(peaks.values())


@contextmanager
def worker_memory(run, *, adaptive=False):
    # The host Popen PID belongs to Podman. Measure in the actual Python worker.
    stop = Event()

    def publish():
        with suppress(OSError):
            save(run / "logs/worker-rss.json", peak_rss())
        if adaptive:
            with suppress(OSError, ValueError):
                for line in Path("/proc/self/status").read_text().splitlines():
                    if line.startswith("RssAnon:"):
                        save(
                            run / "logs/worker-memory.json",
                            {
                                "anonymous_bytes": int(line.split()[1]) * 1024,
                                "sampled_at": time.monotonic(),
                            },
                        )
                        break

    def sample():
        while not stop.wait(1 if adaptive else 5):
            publish()

    thread = Thread(target=sample, daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join()
        publish()
        if adaptive:
            with suppress(OSError):
                (run / "logs/worker-memory.json").unlink(missing_ok=True)


class Monitor:
    """Use existing cancellation polls; quiet logs are advisory, never a deadline."""

    def __init__(self, run, notify, cancelled):
        self.run = run
        self.notify = notify
        self.cancelled = cancelled
        self.start = self.last = self.sent = time.monotonic()
        self.stage = "Preparing"
        self.stamps = {}
        self.peak = 0

    def event(self, update):
        if isinstance(update, Progress):
            self.stage = update.message
            self.last = time.monotonic()
        self.notify(update)

    def worker_peak(self):
        with suppress(OSError, ValueError):
            return load(self.run / "logs/worker-rss.json")
        return None

    def poll(self):
        if self.cancelled():
            return True
        if time.monotonic() - self.sent >= 5:
            self.refresh()
        return False

    def refresh(self, peak=0):
        now = time.monotonic()
        for name in (
            "logs/fixtures.log",
            "logs/worker.log",
            "logs/runtime.log",
            "logs/report.log",
            "traces/phases.jsonl",
            "traces/metal/.logs/profile_log_device.csv",
        ):
            with suppress(OSError):
                stamp = (self.run / name).stat().st_mtime_ns
                if stamp != self.stamps.get(name):
                    self.last = now
                    self.stamps[name] = stamp
        self.peak = max(self.peak, peak or 0, self.worker_peak() or 0)
        self.sent = now
        idle = int(now - self.last)
        self.notify(
            Activity(
                self.stage, int(now - self.start), idle, self.peak or None, idle >= QUIET_SECONDS
            )
        )
