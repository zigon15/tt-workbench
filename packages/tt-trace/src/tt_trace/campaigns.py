"""Campaign store readers. Usable without a profiler, device or desktop."""

import fcntl
import os
import re
from datetime import UTC, datetime
from pathlib import Path

from .artifacts import load
from .ranking import fingerprint


def store_path(output, kind, name):
    if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", name):
        raise ValueError(f"Invalid {kind} ID")
    path = Path(output).resolve() / kind / name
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
    for stage in state["stages"]:
        if stage["status"] in ("captured", "completed"):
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
