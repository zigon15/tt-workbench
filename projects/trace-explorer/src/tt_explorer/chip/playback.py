"""Index TT-NPE transfers and map a step cursor to dispatch-local cycles."""

from bisect import bisect_left, bisect_right
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache

from tt_topology import Link, payload_route
from tt_trace.npe.timeline import link, read_timeline

from .residency import Residency, allocations, lifetimes


class Step:
    """Join simulated dispatches in selection order. Reserve a stop for every missing call."""

    def __init__(self, rows, histories=None):
        self.rows = rows
        self.histories = histories or {}
        self.offsets = []
        self.missing = []
        self.count = 0
        for row in rows:
            self.offsets.append(self.count)
            history = self.histories.get(row.get("event_id"))
            if history is not None:
                # Include the settled final state, even when completion falls
                # exactly on a timestep boundary or the final pop comes later.
                self.count += max(row.get("end_cycle", 0), history.end) + 1
            elif "error" in row:
                self.missing.append(self.count)
                self.count += 1
            else:
                self.count += row["end_cycle"]

    @classmethod
    def reconstruct(cls, run, rows, cancelled):
        index = {e["id"]: i for i, e in enumerate(run.events)}
        ranges = allocations(run)
        histories = {}
        previous, live, last = None, set(), -2
        for row in rows:
            if cancelled():
                raise KeyboardInterrupt
            uid = row["event_id"]
            pos = index[uid]
            event = run.events[pos]
            key = event.get("device"), event.get("dispatch_id")
            group = run.traffic.get(key)
            if "error" in row:
                previous = None
                continue
            transfers = read_timeline(row["timeline"])["transfers"] if "timeline" in row else []
            origin = row["trace_origin_tick"]
            current = lifetimes(run, ranges.get(key), event)
            carry = previous.carry(live & current) if previous and pos == last + 1 else None
            previous = Residency(run.chip, transfers, group, origin, carry)
            histories[uid] = previous
            live, last = current, pos
        return cls(rows, histories)

    def locate(self, cycle):
        index = bisect_right(self.offsets, cycle) - 1
        return index, cycle - self.offsets[index]

    def peak_bytes(self, bank_type):
        """Largest seekable fill on any one bank, fixed across the entire selection."""
        return max(
            (
                change.resident
                for history in self.histories.values()
                for key, changes in history.history.items()
                if isinstance(key, bank_type)
                for i, change in enumerate(changes)
                # A push and pop at the same tick have just one visible state.
                if i + 1 == len(changes) or changes[i + 1].cycle != change.cycle
            ),
            default=0,
        )

    def channel_gain(self, capacity):
        """Keep small fills visible without rescaling when the cursor crosses a dispatch."""
        peak = self.peak_bytes(int)
        if not peak or not capacity:
            return 1
        # Leave headroom at the highest observed level. The outer rim always
        # measures reservations against real channel capacity.
        return 1 << min(20, max(0, (capacity // (2 * peak)).bit_length() - 1))

    def stop_before_gap(self, current, target):
        i = bisect_right(self.missing, current)
        return min(target, self.missing[i]) if i < len(self.missing) else target


@dataclass(frozen=True)
class Focus:
    noc: int | None = None
    tile: tuple | None = None
    hop: Link | None = None

    def accepts(self, chip, packet):
        if self.noc is not None and self.noc != packet.noc:
            return False
        if self.hop is not None:
            return self.hop in packet.hops
        if self.tile is None:
            return True
        points = (packet.source, *packet.targets)
        if self.tile in chip.bank:
            return any(chip.bank.get(p) == chip.bank[self.tile] for p in points)
        return self.tile in points


@lru_cache(maxsize=4096)
def tree(width, height, noc, source, targets):
    """The shared multicast prefix is traversed once. Branches advance at the same hop rate."""
    hops = payload_route(width, height, noc, source, targets)
    depth = {source: 0}
    levels = defaultdict(list)
    for hop in hops:
        level = depth[hop.start]
        levels[level].append(hop)
        depth[hop.end] = level + 1
    return hops, tuple(tuple(group) for group in levels.values()), depth


class Packet:
    """One modelled transfer, possibly a multicast or a sequence of packets."""

    def __init__(self, chip, row):
        self.id = row["id"]
        self.noc = int(row["route"][0]["noc_type"][-1])
        _, y, x = row["src"]
        self.source = x, y
        self.targets = tuple((x, y) for _, y, x in row["dst"])
        self.start, self.end = row["start_cycle"], row["end_cycle"]
        self.size = row["total_bytes"]
        self.issue = row["issue_tick"]
        self.hops, self.levels, self.depth = tree(
            chip.width, chip.height, self.noc, self.source, self.targets
        )


class Dispatch:
    def __init__(self, chip, path, residency=None):
        data = read_timeline(path) if path else {"frames": [], "transfers": []}
        self.chip = chip
        self.frames = data["frames"]
        self.width = self.frames[0]["end_cycle"] if self.frames else 1
        self.residency = residency
        self.packets = {row["id"]: Packet(chip, row) for row in data["transfers"]}
        self.end = max((p.end for p in self.packets.values()), default=0)
        self.focus = None
        self.filter(Focus())

    def filter(self, focus):
        if self.focus == focus:
            return
        self.focus = focus
        self.visible = {
            k: packet for k, packet in self.packets.items() if focus.accepts(self.chip, packet)
        }
        self.starts = sorted({p.start for p in self.visible.values()})
        self.hops = {hop for p in self.visible.values() for hop in p.hops}
        self._samples = {}

    def transaction(self, cycle, direction):
        if direction > 0:
            i = bisect_right(self.starts, cycle)
            return self.starts[i] if i < len(self.starts) else None
        i = bisect_left(self.starts, cycle)
        return self.starts[i - 1] if i else None

    def active(self, index):
        if index >= len(self.frames):
            return []
        return [
            self.visible[k] for k in self.frames[index]["active_transfers"] if k in self.visible
        ]

    def samples(self, index):
        """A pin limits visible routes. A shared link still carries its full modelled demand."""
        if index >= len(self.frames):
            return {}, {}
        if index in self._samples:
            return self._samples[index]
        restricted = self.focus.tile is not None or self.focus.hop is not None
        if restricted:
            active = self.active(index)
            hops = {hop for p in active for hop in p.hops}
            ports = {(p.noc, xy) for p in active for xy in (p.source, *p.targets)}
        links, terminals = {}, {}
        for entry in self.frames[index]["link_demand"]:
            _, y, x, name, rate = entry
            noc = int(name[3])
            if self.focus.noc not in (None, noc):
                continue
            if name.endswith(("_IN", "_OUT")):
                if not restricted or (noc, (x, y)) in ports:
                    terminals[noc, (x, y)] = max(rate, terminals.get((noc, (x, y)), 0))
            else:
                hop = link(self.chip, entry)
                if not restricted or hop in hops:
                    links[hop] = rate
        if len(self._samples) >= 128:
            self._samples.pop(next(iter(self._samples)))
        self._samples[index] = links, terminals
        return links, terminals

    def peaks(self):
        """Yield one representative per local maximum, including a plateau or the final frame."""
        previous = 0
        summit = None
        for i, frame in enumerate(self.frames):
            rate = frame["peak_link_bytes_per_cycle"]
            if rate and self.focus != Focus():
                links, _ = self.samples(i)
                rate = (
                    links.get(self.focus.hop, 0)
                    if self.focus.hop
                    else max(links.values(), default=0)
                )
            if rate > previous:
                summit = i
            elif rate < previous and summit is not None:
                yield previous, self.peak_cycle(summit)
                summit = None
            previous = rate
        if summit is not None:
            yield previous, self.peak_cycle(summit)

    def peak_cycle(self, index):
        # A transfer may begin partway through the peak timestep. Prefer a
        # cycle inside that transfer so the liquid view shows the activity.
        links, _ = self.samples(index)
        hop = self.focus.hop or max(links, key=links.get, default=None)
        frame = self.frames[index]
        for packet in self.active(index):
            if hop in packet.hops:
                first = max(frame["start_cycle"], packet.start)
                last = min(frame["end_cycle"], packet.end) - 1
                if first <= last:
                    return (first + last) // 2
        return frame["start_cycle"]
