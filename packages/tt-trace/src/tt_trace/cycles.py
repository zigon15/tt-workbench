"""Read dispatch timing from TT-Metal's device profiler."""

import csv
from collections import defaultdict
from dataclasses import dataclass

from .compact import archive_path, read_header


@dataclass(frozen=True)
class KernelSpan:
    """Device cycles since reset. An unmatched start locates a dispatch only."""

    start: int
    end: int | None

    @property
    def duration(self):
        return self.end - self.start if self.end is not None else None


def read_kernel_cycles(run, *, strict=False):
    """Match markers per core and RISC, then take the envelope across parallel kernels."""
    if snapshot := archive_path(run):
        return {
            (device, dispatch): KernelSpan(start, end)
            for device, dispatch, start, end in read_header(snapshot)["cycles"]
        }
    path = run / "traces/metal/.logs/profile_log_device.csv"
    if not path.is_file():
        return {}

    markers = defaultdict(dict)
    incomplete = set()
    try:
        with path.open(newline="") as stream:
            next(stream, None)  # Architecture and chip frequency
            reader = csv.DictReader(stream, skipinitialspace=True)
            if strict and not {
                "PCIe slot",
                "run host ID",
                "zone name",
                "type",
                "time[cycles since reset]",
                "core_x",
                "core_y",
                "RISC processor type",
            } <= set(reader.fieldnames or []):
                raise ValueError(f"Invalid device timing header: {path}")
            for row in reader:
                zone = row.get("zone name")
                if zone not in ("BRISC-KERNEL", "NCRISC-KERNEL", "TRISC-KERNEL"):
                    continue
                try:
                    key = int(row["PCIe slot"]), int(row["run host ID"])
                except (KeyError, TypeError, ValueError):
                    continue
                try:
                    tick = int(row["time[cycles since reset]"])
                    core = int(row["core_x"]), int(row["core_y"]), row["RISC processor type"]
                    phase = row["type"]
                except (KeyError, TypeError, ValueError):
                    incomplete.add(key)
                    continue
                pair = markers[key].setdefault(core, {})
                if (
                    tick < 0
                    or not core[2]
                    or phase not in ("ZONE_START", "ZONE_END")
                    or phase in pair
                ):
                    incomplete.add(key)
                    continue
                pair[phase] = tick
    except (OSError, UnicodeError, csv.Error):
        if strict:
            raise
        return {}  # An unreadable optional profile must not prevent replay.

    spans = {}
    for key, cores in markers.items():
        starts = [pair["ZONE_START"] for pair in cores.values() if "ZONE_START" in pair]
        if not starts:
            continue
        complete = key not in incomplete and all(
            len(pair) == 2 and pair["ZONE_END"] > pair["ZONE_START"] for pair in cores.values()
        )
        end = max(pair["ZONE_END"] for pair in cores.values()) if complete else None
        spans[key] = KernelSpan(min(starts), end)
    return spans
