"""Campaign store readers. Usable without a profiler, device or desktop."""

import fcntl
import os
import re
from datetime import UTC, datetime
from pathlib import Path

from .artifacts import load
from .ranking import fingerprint


def benchmark_frontend(benchmark):
    """Full included both frontends before frontend selection was recorded."""
    return benchmark.get("frontend", "both" if benchmark["tier"] == "full" else "xla")


def share_frontend(left, right):
    a, b = benchmark_frontend(left), benchmark_frontend(right)
    return a == b or "both" in (a, b)


def resource_summary(sample):
    def gib(name):
        value = sample.get(name)
        return "—" if value is None else f"{value / 2**30:.1f}"

    cpu = sample.get("cpu_pct")
    wait = sample.get("wait_s", 0)
    return (
        f"Adaptive · RAM {gib('used_bytes')} / {gib('total_bytes')} GiB "
        f"({sample['ram_target']}% target) · available {gib('available_bytes')} GiB · "
        f"peak {gib('peak_used_bytes')} GiB · CPU {f'{cpu:.0f}%' if cpu is not None else '—'} · "
        f"{sample['active']}/{sample['workers']} workers · {sample['queued']} queued · "
        + sample["reason"]
        + (f" ({wait:.0f}s)" if wait else "")
    )


def store_path(output, kind, name, *, linked=False):
    if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", name):
        raise ValueError(f"Invalid {kind} ID")
    path = Path(output).resolve() / kind / name
    if linked:
        from .layout import read_stores

        matches = [
            root / kind / name for root in read_stores(output) if (root / kind / name).is_dir()
        ]
        if len(matches) > 1:
            raise ValueError(f"Ambiguous {kind} ID: {name}")
        if matches:
            path = matches[0]
    if path.resolve() != path or not path.is_dir():
        raise ValueError(f"Unknown {kind} ID: {name}")
    return path


def read_campaign(folder):
    state = load(folder / "campaign.json")
    if state.get("version") != 1 or state.get("id") != folder.name:
        raise ValueError("Invalid campaign identity")
    return state


def configuration(folder, state):
    spec = load(folder / "configuration.json")
    if fingerprint(spec) != state["configuration_sha256"]:
        raise ValueError("Campaign configuration changed; start a new campaign")
    return spec


def active(folder):
    fd = os.open(folder, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
        return False
    except BlockingIOError:
        return True
    finally:
        os.close(fd)


def status(folder):
    state = read_campaign(folder)
    if state["status"] in ("running", "waiting", "pausing") and not active(folder):
        state = read_campaign(folder)
        if state["status"] in ("running", "waiting", "pausing"):
            state["status"] = "interrupted"
    remaining = []
    overlap = state.get("overlap") and state.get("current") == "shared"
    if overlap:
        estimate = state["shared_estimate"]
        seconds = estimate["seconds"]
        elapsed = (datetime.now(UTC) - datetime.fromisoformat(estimate["as_of"])).total_seconds()
        if seconds is None or elapsed >= seconds:
            state["eta_seconds"] = None
            return state
        remaining.append(seconds - int(elapsed))
    for stage in state["stages"]:
        if stage["status"] in ("captured", "completed"):
            continue
        if overlap and stage.get("shared_queue"):
            continue
        estimate = stage.get("estimate", {}).get("seconds")
        if estimate is None:
            state["eta_seconds"] = None
            return state
        start = stage["estimate"].get("as_of") or stage.get("started_at")
        if start:
            elapsed = datetime.now(UTC) - datetime.fromisoformat(start)
            estimate -= int(elapsed.total_seconds())
            if estimate <= 0:
                state["eta_seconds"] = None
                return state
        remaining.append(estimate)
    state["eta_seconds"] = sum(remaining)
    return state


def campaigns(output):
    for marker in sorted((Path(output) / "campaigns").glob("*/campaign.json"), reverse=True):
        try:
            yield status(store_path(output, "campaigns", marker.parent.name))
        except (OSError, KeyError, TypeError, ValueError):
            continue


def protected_suites(output):
    return {
        stage["suite"]
        for state in campaigns(output)
        for stage in state["stages"]
        if stage.get("suite") and state["status"] not in ("completed", "cancelled")
    }
