"""Tensor footprints and measured buffer lifetimes, in bytes."""

import csv
import math
import re
from bisect import bisect_right
from collections import defaultdict
from dataclasses import dataclass

WIDTH = {
    "BOOL": 1,
    "INT8": 1,
    "UINT8": 1,
    "FLOAT16": 2,
    "BFLOAT16": 2,
    "UINT16": 2,
    "INT16": 2,
    "FLOAT32": 4,
    "INT32": 4,
    "UINT32": 4,
    "INT64": 8,
    "FLOAT64": 8,
}


@dataclass(frozen=True)
class Tensor:
    label: str
    dtype: str
    shape: tuple
    padded: tuple
    placement: str

    def size(self, padded=False):
        width = WIDTH.get(self.dtype)
        if width:
            return width * math.prod(self.padded if padded else self.shape)
        return None


def tensor_rows(label, spec):
    if isinstance(spec, list):
        for i, member in enumerate(spec):
            yield from tensor_rows(f"{label} {i}", member)
        return
    if not isinstance(spec, dict) or "shape" not in spec:
        return
    shape = spec["shape"]
    if isinstance(shape, dict):
        # TT-NN emits W,Z,Y,X in padded[logical] notation.
        dims = [re.fullmatch(r"(\d+)\[(\d+)\]", str(shape.get(k))) for k in "WZYX"]
        if not all(dims):
            return
        padded = tuple(int(d[1]) for d in dims)
        logical = tuple(int(d[2]) for d in dims)
        storage = spec.get("storage_type")
        memory = storage.get("memory_config", {}) if isinstance(storage, dict) else {}
        placement = " · ".join(
            filter(
                None,
                [
                    memory.get("buffer_type"),
                    spec.get("layout"),
                    memory.get("memory_layout"),
                ],
            )
        )
    elif isinstance(shape, list) and all(isinstance(n, int) and n >= 0 for n in shape):
        logical = padded = tuple(shape)
        placement = "CPU"
    else:
        return
    yield Tensor(
        label, spec.get("dtype", "").removeprefix("torch.").upper(), logical, padded, placement
    )


@dataclass(frozen=True)
class Allocation:
    address: int
    size: int
    start: int
    end: int


class Pool:
    """Aggregate live TT buffer bytes, including changes between dispatch messages."""

    def __init__(self, records):
        self.records = records
        deltas = defaultdict(int)
        for block in records:
            deltas[block.start] += block.size
            if block.end >= 0:
                deltas[block.end] -= block.size
        self.times = sorted(deltas)
        self.totals = [0]
        for ns in self.times:
            self.totals.append(self.totals[-1] + deltas[ns])
        self.peak = max(self.totals)

    def live(self, ns):
        return self.totals[bisect_right(self.times, ns)] if ns is not None else None

    def active(self, ns):
        if ns is None:
            return []
        return [b for b in self.records if b.start <= ns and (b.end < 0 or ns < b.end)]


def read_locations(path, mock_meshes=()):
    """Index pools and any explicitly located L1 or DRAM allocations in one CSV pass."""
    if not path.is_file():
        return {}, {}, {}
    prefixes = tuple(f"Device {mesh} " for mesh in mock_meshes)
    by_name = defaultdict(list)
    by_core = defaultdict(list)
    by_channel = defaultdict(list)
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            if row["pool"].startswith(prefixes):
                continue
            block = Allocation(*(int(row[k]) for k in ("address", "bytes", "alloc_ns", "free_ns")))
            by_name[row["pool"]].append(block)
            kind = row["pool"].rpartition(" ")[2]
            if kind in ("L1", "L1_SMALL") and all(
                row.get(k) for k in ("device", "core_x", "core_y")
            ):
                point = int(row["core_x"]), int(row["core_y"])
                by_core[int(row["device"]), point].append(block)
            if kind == "DRAM" and row.get("device") and row.get("channel"):
                by_channel[int(row["device"]), int(row["channel"])].append(block)
    return (
        {name: Pool(records) for name, records in sorted(by_name.items())},
        {key: Pool(records) for key, records in by_core.items()},
        {key: Pool(records) for key, records in by_channel.items()},
    )


def read_pools(path, mock_meshes=()):
    return read_locations(path, mock_meshes)[:2]


def allocations(path, mock_meshes=()):
    return read_pools(path, mock_meshes)[0]
