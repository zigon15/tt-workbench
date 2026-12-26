"""Qt-free NoC map measurements shared by the chip panes and archive writers."""

import csv
import math
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from functools import lru_cache

from tt_memory import Allocation, Pool
from tt_topology import payload_route

# TT-NPE's Blackhole link_bandwidth. This is a modeling assumption, not a
# conversion between the TT-Sim clock and silicon time.
DEFAULT_CAPACITY = 60.9

METRICS = {
    "bytes": ("Data volume", "B"),
    "bytes_per_tick": ("Flow rate", "B/tick"),
    "commands": ("Transfer count", "commands"),
    "flows": ("Distinct flows", "flows"),
    "shared_flows": ("Shared flows", "flows"),
    "sources": ("Source count", "sources"),
    "destinations": ("Destination count", "destinations"),
    "distance_hops": ("Data distance", "hops"),
    "byte_hops": ("Transport cost", "B·hops"),
    "pressure_pct": ("Link pressure", "%"),
}
TILE_METRICS = {
    "injected_bytes": ("Data sent", "B"),
    "received_bytes": ("Data received", "B"),
    "io_bytes": ("Endpoint I/O", "B"),
    "transit_bytes": ("Router transit", "B"),
    "dram_bytes": ("DRAM traffic", "B"),
    "active": ("Core activity", "active"),
    "l1_bytes": ("Core L1", "B"),
}
NOC_TILE_METRICS = tuple(k for k in TILE_METRICS if k not in ("active", "l1_bytes"))


def comparison(a, b):
    """Keep the original samples and a signed difference in their native units."""
    return a, b, a - b if a is not None and b is not None else None


def core_pools(path, mock_prefixes=()):
    """Only use explicitly located L1 records. A device pool cannot be divided across cores."""
    if not path.is_file():
        return {}
    records = defaultdict(list)
    with path.open(newline="") as stream:
        rows = csv.DictReader(stream)
        if not {"device", "core_x", "core_y"} <= set(rows.fieldnames or []):
            return {}
        for row in rows:
            if row["pool"].startswith(mock_prefixes):
                continue
            if row["pool"].split()[-1:] != ["L1"] or not all(
                row[k] for k in ("device", "core_x", "core_y")
            ):
                continue
            point = (int(row["core_x"]), int(row["core_y"]))
            records[int(row["device"]), point].append(
                Allocation(*(int(row[k]) for k in ("address", "bytes", "alloc_ns", "free_ns")))
            )
    return {key: Pool(rows) for key, rows in records.items()}


def normalized(value, maximum, log=False):
    if value is None or not maximum or value <= 0:
        return 0.0
    if log:
        return min(1.0, math.log1p(value) / math.log1p(maximum))
    return min(1.0, value / maximum)


@lru_cache(maxsize=8192)
def paths(width, height, noc, source, targets):
    if source is None or not targets:
        return ()
    routes = []
    for target in targets:
        hops = payload_route(width, height, noc, source, (target,))
        if not hops and source != target:
            return ()
        routes.append(hops)
    return tuple(routes)


def distance(chip, command):
    """Mean receiver distance and distinct payload hops for one command."""
    routes = paths(chip.width, chip.height, command.noc, command.source, command.destinations)
    if not routes:
        return None, None
    if len(routes) == 1:
        return len(routes[0]), len(routes[0])
    return sum(map(len, routes)) / len(routes), len({hop for path in routes for hop in path})


@dataclass
class Load:
    size: int = 0
    count: int = 0
    weighted: float = 0
    cost: int = 0
    flows: int = 0
    sources: set = field(default_factory=set)
    destinations: set = field(default_factory=set)

    def add(self, size, count, source, targets, hops, tree):
        self.size += size
        self.count += count
        self.weighted += size * hops
        self.cost += size * tree
        self.flows += 1
        self.sources.add(source)
        self.destinations.update(targets)

    def values(self, ticks, capacity):
        rate = self.size / ticks if ticks else None
        return {
            "uniform": 1,
            "bytes": self.size,
            "bytes_per_tick": rate,
            "commands": self.count,
            "flows": self.flows,
            "shared": self.flows > 1,
            "shared_flows": self.flows if self.flows > 1 else 0,
            "sources": len(self.sources),
            "destinations": len(self.destinations),
            "distance_hops": self.weighted / self.size if self.size else None,
            "byte_hops": self.cost,
            "pressure_pct": 100 * rate / capacity if rate is not None else None,
            "link_capacity_bpt": capacity,
        }


@dataclass
class MapMetrics:
    links: dict = field(default_factory=dict)
    pairs: dict = field(default_factory=dict)
    tiles: dict = field(default_factory=dict)
    noc_tiles: dict = field(default_factory=dict)
    timed: bool = False

    def peak_pressure(self):
        """Peak directed-link pressure per fabric for the selected commands."""
        peaks = [0, 0] if self.timed else [None, None]
        for hop, row in self.links.items():
            if row["pressure_pct"] is not None:
                peaks[hop.noc] = max(peaks[hop.noc], row["pressure_pct"])
        return tuple(peaks)

    def compare(self, domain, key, visible=None):
        """Compare independent outgoing peaks at each physical coordinate."""
        if key in NOC_TILE_METRICS:
            return {point: row[key] for point, row in self.noc_tiles.items()}
        # No traffic means zero load. Distance needs payload, and rates need timing.
        empty = (
            None
            if key == "distance_hops"
            or (key in ("pressure_pct", "bytes_per_tick") and not self.timed)
            else 0
        )
        values = {point: [empty, empty] for point in self.noc_tiles}
        for edge, row in getattr(self, domain).items():
            if visible is not None and edge not in visible:
                continue
            point, noc = (edge.start, edge.noc) if domain == "links" else (edge[0], edge[2])
            samples = values.setdefault(point, [empty, empty])
            value = row[key]
            if value is not None:
                samples[noc] = max(samples[noc] or 0, value)
        return {point: comparison(*samples) for point, samples in values.items()}

    def outgoing(self, domain, key, visible=None):
        """Hottest outgoing lane or endpoint pair at each source coordinate."""
        if key in TILE_METRICS:
            return {point: row[key] for point, row in self.tiles.items()}
        values = {}
        for edge, row in getattr(self, domain).items():
            if visible is not None and edge not in visible:
                continue
            point = edge.start if domain == "links" else edge[0]
            value = row[key]
            if value is not None:
                values[point] = max(value, values.get(point, 0))
        return values

    def maxima(self):
        maxima = {}
        for domain in ("links", "pairs", "tiles"):
            for row in getattr(self, domain).values():
                for key, value in row.items():
                    if value is not None and (key in METRICS or key in TILE_METRICS):
                        pair = (domain, key)
                        maxima[pair] = max(value, maxima.get(pair, 0))
        for row in self.noc_tiles.values():
            for key, (a, b, _) in row.items():
                if a is not None:
                    pair = ("noc_tiles", key)
                    maxima[pair] = max(a, b, maxima.get(pair, 0))
        return maxima

    def tile_rows(self):
        """Export the heat values at the source of every arrow, even for hidden metrics."""
        peaks = {}
        split = {}
        for name, domain in (("link", "links"), ("pair", "pairs")):
            peaks[name] = {key: self.outgoing(domain, key) for key in METRICS}
            split[name] = {key: self.compare(domain, key) for key in METRICS}
        for point, row in self.tiles.items():
            yield {
                "xy": point,
                **row,
                "noc_tile": self.noc_tiles.get(point),
                **{
                    f"noc_{name}": {k: by_tile.get(point) for k, by_tile in fields.items()}
                    for name, fields in split.items()
                },
                **{
                    f"peak_{name}": {k: by_tile.get(point) for k, by_tile in fields.items()}
                    for name, fields in peaks.items()
                },
            }


def measure(chip, group, transfers, capacity=DEFAULT_CAPACITY):
    """Reduce repeated commands before walking the routes, once per distinct flow."""
    if not chip or not group:
        return MapMetrics()
    totals = defaultdict(Counter)
    flows = defaultdict(lambda: [0, 0])
    for t in transfers:
        if t.source in chip.tiles:
            totals[t.source]["sent", t.noc] += t.size
        for dest in t.destinations:
            if dest in chip.tiles:
                totals[dest]["received", t.noc] += t.size
        flow = flows[t.noc, t.source, t.destinations]
        flow[0] += t.size
        flow[1] += 1

    links, pairs = defaultdict(Load), defaultdict(Load)
    for (noc, src, dests), (size, count) in flows.items():
        routes = paths(chip.width, chip.height, noc, src, dests)
        if not routes:
            continue
        if len(routes) == 1:
            hops = routes[0]
            pairs[src, dests[0], noc].add(size, count, src, dests, len(hops), len(hops))
            for link in hops:
                links[link].add(size, count, src, dests, len(hops), len(hops))
                if link.start != src:
                    totals[link.start]["transit", noc] += size
            continue
        # A branch contributes to the distance and sink count only on links
        # which actually carry it. Common multicast prefixes carry one copy.
        tree = defaultdict(list)
        for dest, hops in zip(dests, routes):
            pairs[src, dest, noc].add(size, count, src, (dest,), len(hops), len(hops))
            for link in hops:
                tree[link].append((dest, len(hops)))
        for link, receivers in tree.items():
            mean = sum(d for _, d in receivers) / len(receivers)
            links[link].add(size, count, src, (d for d, _ in receivers), mean, len(tree))
            if link.start != src:
                totals[link.start]["transit", noc] += size

    result = MapMetrics(timed=bool(group.ticks))
    for hop, load in links.items():
        result.links[hop] = load.values(group.ticks, capacity)
    for (src, dst, noc), load in pairs.items():
        row = load.values(group.ticks, capacity)
        # A direct endpoint arrow spans many links. Show the worst shared
        # resource along that route for contention-related quantities.
        route = payload_route(chip.width, chip.height, noc, src, (dst,))
        for key in ("pressure_pct", "sources", "destinations", "flows", "shared_flows"):
            if key == "pressure_pct" and not group.ticks:
                continue
            row[key] = max((result.links[hop][key] for hop in route), default=None)
        row["shared"] = bool(row["shared_flows"])
        result.pairs[src, dst, noc] = row
    for point, kind in chip.tiles.items():
        values = totals[point]
        sent = values["sent", 0], values["sent", 1]
        received = values["received", 0], values["received", 1]
        io = sent[0] + received[0], sent[1] + received[1]
        split = {
            "injected_bytes": comparison(*sent),
            "received_bytes": comparison(*received),
            "io_bytes": comparison(*io),
            "transit_bytes": comparison(values["transit", 0], values["transit", 1]),
            "dram_bytes": comparison(*io) if kind == "DRAM" else comparison(None, None),
        }
        result.noc_tiles[point] = split
        result.tiles[point] = {
            **{key: a + b if a is not None else None for key, (a, b, _) in split.items()},
            "active": int(point in group.cores) if kind == "Tensix" and group.cores else None,
            "l1_bytes": None,
        }
    return result
