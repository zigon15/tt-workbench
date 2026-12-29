"""Seekable, per-bank reconstruction from addressed transfers and buffer observations."""

import json
from bisect import bisect_right
from collections import defaultdict
from dataclasses import dataclass


def bank(chip, point):
    """All ports of a DRAM channel name the same byte address space."""
    return chip.bank.get(point, point)


def _subtract(spans, lo, hi):
    for start, stop in spans:
        if stop <= lo or start >= hi:
            yield start, stop
        else:
            if start < lo:
                yield start, lo
            if stop > hi:
                yield hi, stop


class Ranges:
    """Disjoint half-open byte intervals. Copies leave their source intact."""

    def __init__(self):
        self.spans = []
        self.size = 0

    def add(self, lo, hi):
        i = bisect_right(self.spans, (lo, float("inf")))
        if i and self.spans[i - 1][1] >= lo:
            i -= 1
        j = i
        while j < len(self.spans) and self.spans[j][0] <= hi:
            start, stop = self.spans[j]
            lo, hi = min(lo, start), max(hi, stop)
            self.size -= stop - start
            j += 1
        self.spans[i:j] = [(lo, hi)]
        self.size += hi - lo

    def remove(self, lo, hi):
        self.spans = list(_subtract(self.spans, lo, hi))
        self.size = sum(b - a for a, b in self.spans)


@dataclass(frozen=True, slots=True)
class Change:
    cycle: int
    action: str
    address: int | None
    size: int
    resident: int
    estimated: bool
    cb: int | None = None
    proc: str | None = None
    command: int | None = None


class Residency:
    """Index changes once. No mutable playback state is needed for reverse scrubbing."""

    def __init__(self, chip, transfers, group, origin, initial=None):
        self.origin = origin
        self.history = defaultdict(list)
        self.end = 0
        self.estimated = False
        self.spans = defaultdict(Ranges)
        pending = []
        commands = group.transfers if group else ()
        for key, regions in (initial or {}).items():
            for lo, hi in regions:
                pending.append((0, "carry", key, lo, hi - lo, None, None, None, 0))
        for t in transfers:
            i = t.get("command_index")
            raw = commands[i] if i is not None and 0 <= i < len(commands) else None
            if raw and raw.timestamp != t["issue_tick"]:
                raw = None
            size = t["total_bytes"]
            issue = max(0, t["issue_tick"] - origin)
            _, y, x = t["src"]
            pending.append(
                (
                    issue,
                    "source",
                    bank(chip, (x, y)),
                    raw.src_addr if raw else None,
                    size,
                    None,
                    None,
                    i,
                    issue,
                )
            )
            for _, y, x in t["dst"]:
                pending.append(
                    (
                        t["end_cycle"],
                        "arrival",
                        bank(chip, (x, y)),
                        raw.dst_addr if raw else None,
                        size,
                        None,
                        None,
                        i,
                        issue,
                    )
                )
        for e in group.buffer_events if group else ():
            point = e["sx"], e["sy"]
            lo, size = e["address"], e["bytes"]
            if (
                e["cb_event"] not in ("reserve", "push", "pop")
                or chip.tiles.get(point) != "Tensix"
                or lo < 0
                or size <= 0
                or (chip.l1 and lo + size > chip.l1)
            ):
                continue
            cycle = max(0, e["timestamp"] - origin)
            pending.append(
                (cycle, e["cb_event"], point, lo, size, e["cb_index"], e["proc"], None, cycle)
            )

        # A real push/pop can precede a modelled completion. A late estimate
        # must never resurrect a range already consumed since its issue.
        releases = defaultdict(list)
        anonymous = defaultdict(int)
        priority = {"carry": 0, "reserve": 1, "source": 2, "arrival": 3, "push": 4, "pop": 5}
        pending.sort(key=lambda e: (e[0], priority[e[1]]))
        for cycle, action, key, lo, size, cb, proc, command, issue in pending:
            ranges = self.spans[key]
            if lo is None:
                # Unknown addresses cannot prove overwrite or reuse. Keep this
                # delivery estimate separate from the union of known ranges.
                if action == "arrival":
                    anonymous[key] += size
                else:
                    anonymous[key] = max(anonymous[key], size - ranges.size)
                self.estimated = True
            elif action == "pop":
                ranges.remove(lo, lo + size)
                releases[key].append((cycle, lo, lo + size))
            elif action != "reserve":
                parts = [(lo, lo + size)]
                if action == "arrival":
                    for when, start, stop in reversed(releases[key]):
                        if when < issue or not parts:
                            break
                        parts = list(_subtract(parts, start, stop))
                for start, stop in parts:
                    ranges.add(start, stop)
            self.history[key].append(
                Change(
                    cycle,
                    action,
                    lo,
                    size,
                    ranges.size + anonymous[key],
                    bool(anonymous[key]),
                    cb,
                    proc,
                    command,
                )
            )
            self.end = cycle

    def at(self, key, cycle):
        changes = self.history.get(key, ())
        i = bisect_right(changes, cycle, key=lambda item: item.cycle)
        return changes[i - 1] if i else None

    def levels(self, cycle):
        return {k: item for k in self.history if (item := self.at(k, cycle))}

    def carry(self, live):
        """Retain only regions with proof of the same allocation generation."""
        result = defaultdict(list)
        for key, ranges in self.spans.items():
            space = "DRAM" if isinstance(key, int) else "L1"
            for kind, base, length, _ in live:
                if space != kind:
                    continue
                for a, b in ranges.spans:
                    lo, hi = max(a, base), min(b, base + length)
                    if lo < hi:
                        result[key].append((lo, hi))
        return result


def allocations(run):
    path = run.path / "traces/metal/residency.jsonl"
    if not path.is_file():
        return {}
    result = {}
    with path.open("rb") as stream:
        for line in stream:
            try:
                data = json.loads(line)
                if data["mesh"] in run.meta.get("mock_meshes", []):
                    continue
                key = data["device"], data["dispatch_id"]
                if not all(
                    space in ("L1", "DRAM")
                    and type(base) is int
                    and base >= 0
                    and type(size) is int
                    and size > 0
                    for space, base, size in data["ranges"]
                ):
                    result[key] = None
                    continue
                result[key] = data if key not in result else None
            except (ValueError, TypeError, KeyError):
                continue
    return result


def lifetimes(run, row, event):
    if not row or event.get("tracy_ns") is None:
        return set()
    live = {}
    for space in ("L1", "DRAM"):
        pool = run.pools.get(f"Device {row['mesh']} {space}")
        if pool:
            for block in pool.active(event["tracy_ns"]):
                live[space, block.address] = block.start
    return {
        (space, base, size, (row["mesh"], live[space, base]))
        for space, base, size in row["ranges"]
        if (space, base) in live
    }
