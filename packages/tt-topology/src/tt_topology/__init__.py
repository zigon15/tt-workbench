"""Physical chip topology and payload routing, independent of the trace format."""

from functools import lru_cache
from typing import NamedTuple

Point = tuple[int, int]


def xy(value):
    x, y = value.split("-")
    return int(x), int(y)


class Topology:
    def __init__(self, descriptor, captured=False):
        self.captured = captured
        self.arch = descriptor["arch_name"].title()
        self.width = descriptor["grid"]["x_size"]
        self.height = descriptor["grid"]["y_size"]
        self.l1 = descriptor.get("worker_l1_size")
        self.dram = descriptor.get("dram_bank_size")
        self.tiles = {}
        for key, kind in (
            ("functional_workers", "Tensix"),
            ("eth", "Ethernet"),
            ("arc", "ARC"),
            ("pcie", "PCIe"),
            ("router_only", "Router"),
            ("harvested_workers", "Harvested"),
        ):
            for coord in descriptor.get(key, []):
                self.tiles[xy(coord)] = kind
        self.channels = [[xy(s) for s in group] for group in descriptor["dram"]]
        self.bank = {}
        self.endpoints = {}
        for i, channel in enumerate(self.channels):
            for point in channel:
                self.tiles[point] = "DRAM"
                self.bank[point] = i
        for view in descriptor.get("dram_views", []):
            bank = view["channel"]
            for noc, endpoint in enumerate(view["worker_endpoint"]):
                self.endpoints[bank, noc] = self.channels[bank][endpoint]


class Link(NamedTuple):
    """One directed router-to-router hop, in physical NoC 0 coordinates."""

    noc: int
    start: Point
    end: Point

    @property
    def wraps(self):
        return self.end < self.start if self.noc == 0 else self.end > self.start


@lru_cache(maxsize=16384)
def payload_route(width, height, noc, source, destinations):
    """BlackholeA0/NoC/RoutingPaths.md: N0 east→south, N1 north→west.

    For multicast, model a dimension-ordered tree: merge the common links
    to all receivers. TT-Metal's recorded commands omit the broadcast-axis bit.
    Only the data leg is represented; requests and acknowledgements are absent.
    """
    if source is None or noc not in (0, 1):
        return ()
    if any(
        not (isinstance(x, int) and isinstance(y, int) and 0 <= x < width and 0 <= y < height)
        for x, y in (source, *destinations)
    ):
        return ()
    hops = {}
    stride = 1 if noc == 0 else -1
    for target in destinations:
        cursor = source
        for axis in (0, 1) if noc == 0 else (1, 0):
            while cursor[axis] != target[axis]:
                x, y = cursor
                neighbor = ((x + stride) % width, y) if axis == 0 else (x, (y + stride) % height)
                hops[Link(noc, cursor, neighbor)] = None
                cursor = neighbor
    return tuple(hops)
