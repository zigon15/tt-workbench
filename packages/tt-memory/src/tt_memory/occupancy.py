"""Spatial memory samples keyed by physical device and runtime dispatch ID."""

import json
from dataclasses import dataclass, field
from functools import cached_property


@dataclass(frozen=True, slots=True)
class Usage:
    allocated: int
    capacity: int | None
    circular: int | None = None
    dataflow: int | None = None

    @property
    def used(self):
        return self.allocated + (self.circular or 0) + (self.dataflow or 0)

    @property
    def percent(self):
        return 100 * self.used / self.capacity if self.capacity and self.capacity > 0 else None


@dataclass
class Snapshot:
    cores: dict = field(default_factory=dict)
    channels: dict = field(default_factory=dict)
    source: str = "unavailable"
    mesh: int | None = None
    warning: str = ""

    @property
    def located(self):
        return bool(self.cores or self.channels)

    @cached_property
    def fullest(self):
        return tuple(
            max((v.percent for v in values.values() if v.percent is not None), default=None)
            for values in (self.cores, self.channels)
        )

    def at(self, chip, point):
        if point in chip.bank:
            return self.channels.get(chip.bank[point])
        return self.cores.get(point)

    def records(self, chip):
        """One row per worker or physical DRAM channel, including absent samples."""
        for point, kind in chip.tiles.items():
            if kind == "Tensix":
                yield "L1", point, None, self.cores.get(point)
        for channel in range(len(chip.channels)):
            yield "DRAM", None, channel, self.channels.get(channel)

    def export(self, event, chip):
        for space, point, channel, item in self.records(chip):
            yield {
                "event_id": event["id"],
                "device": event.get("device"),
                "dispatch_id": event.get("dispatch_id"),
                "tracy_ns": event.get("tracy_ns"),
                "mesh": self.mesh,
                "space": space,
                "xy": point,
                "channel": channel,
                "source": self.source if item else "unavailable",
                "allocated_bytes": item.allocated if item else None,
                "circular_bytes": item.circular if item else None,
                "dataflow_bytes": item.dataflow if item else None,
                "tracked_bytes": item.used if item else None,
                "capacity_bytes": chip.l1 if space == "L1" else chip.dram,
                "occupancy_pct": item.percent if item else None,
                "warning": self.warning or None,
            }


def _natural(value):
    if type(value) is not int or value < 0:
        raise ValueError("Expected a nonnegative integer")
    return value


def _decode(row, chip, mesh):
    if row["version"] != 1:
        raise ValueError("Unsupported memory record version")
    snapshot = Snapshot(source="reservation", mesh=mesh)
    for x, y, reserved, cb, dfb in row["l1"]:
        point = _natural(x), _natural(y)
        if chip.tiles.get(point) != "Tensix" or point in snapshot.cores:
            raise ValueError("Invalid or duplicate L1 bank")
        snapshot.cores[point] = Usage(_natural(reserved), chip.l1, _natural(cb), _natural(dfb))
    for x, y, reserved in row["dram"]:
        bank = chip.bank.get((_natural(x), _natural(y)))
        if bank is None or bank in snapshot.channels:
            raise ValueError("Invalid or duplicate DRAM channel")
        snapshot.channels[bank] = Usage(_natural(reserved), chip.dram)
    return snapshot


class Occupancy:
    def __init__(self, path, chip, mock_meshes=(), cores=None, channels=None):
        self.chip = chip
        self.cores = cores or {}
        self.channels = channels or {}
        self.samples = {}
        self.rejected = 0
        if chip is None or not path.is_file():
            return
        with path.open("rb") as stream:
            for line in stream:
                key = None
                try:
                    row = json.loads(line)
                    mesh = _natural(row["mesh"])
                    if mesh in mock_meshes:
                        continue
                    key = _natural(row["device"]), _natural(row["dispatch_id"])
                    if key in self.samples:
                        raise ValueError("Duplicate memory snapshot")
                    self.samples[key] = _decode(row, chip, mesh)
                except (KeyError, TypeError, ValueError, UnicodeError):
                    self.rejected += 1
                    if key is not None:
                        self.samples[key] = Snapshot(warning="Invalid or duplicate memory snapshot")

    def __bool__(self):
        return bool(self.cores or self.channels or self.samples)

    def sample(self, event):
        if not self.chip or not event:
            return Snapshot()
        device = event.get("device")
        key = device, event.get("dispatch_id")
        if key in self.samples:
            return self.samples[key]
        result = Snapshot()
        now = event.get("tracy_ns")
        if now is not None:
            for (d, point), pool in self.cores.items():
                if d == device and self.chip.tiles.get(point) == "Tensix":
                    result.cores[point] = Usage(pool.live(now), self.chip.l1)
            for (d, channel), pool in self.channels.items():
                if d == device and 0 <= channel < len(self.chip.channels):
                    result.channels[channel] = Usage(pool.live(now), self.chip.dram)
        if result.located:
            result.source = "located allocations"
        elif self.rejected:
            result.warning = "Incomplete memory log"
        return result
