"""Reconcile TT-NPE v1 timeline data with Explorer's recorded payload commands."""

import json
import math
import subprocess
from collections import Counter
from dataclasses import replace

from tt_topology import Link, payload_route

from ..noc import Transfer


def read_timeline(path):
    result = subprocess.run(["zstd", "-dc", path], check=False, capture_output=True)
    if result.returncode:
        raise ValueError(
            f"Invalid compressed TT-NPE timeline: {result.stderr.decode(errors='replace')}"
        )
    return json.loads(result.stdout)


def link(chip, entry):
    device, y, x, name = entry[:4]
    noc, direction = name.split("_")
    delta = {"EAST": (1, 0), "WEST": (-1, 0), "NORTH": (0, -1), "SOUTH": (0, 1)}
    dx, dy = delta[direction]
    if device != 0 or noc not in ("NOC0", "NOC1"):
        raise ValueError("Unexpected TT-NPE link")
    return Link(int(noc[-1]), (x, y), ((x + dx) % chip.width, (y + dy) % chip.height))


def _point(coords):
    device, row, col = coords
    if device != 0:
        raise ValueError("Multi-chip TT-NPE timelines are unsupported")
    return col, row


def commands(rows, chip):
    # Stateful commands may carry a zero byte count and placeholder coordinates.
    # Independently verify NPE's decoded state, scoped to this issuing RISC and NoC.
    states = {}
    items = []
    for row in rows:
        kind = row.get("type", "")
        if not kind:
            if row.get("zone_phase") == "ZONE_START" and row.get("zone", "").endswith("-KERNEL"):
                issuer = row["sx"], row["sy"], row["proc"]
                for noc in ("NOC_0", "NOC_1"):
                    for read in (False, True):
                        states.pop((*issuer, noc, read), None)
            continue
        key = row["sx"], row["sy"], row["proc"], row.get("noc"), kind.startswith("READ")
        if kind.endswith("SET_STATE"):
            states[key] = row
            continue
        item = Transfer.parse(row, chip)
        if item is None:
            continue
        if "WITH_STATE" in kind:
            state = states.get(key)
            if not state or state["timestamp"] > item.timestamp:
                raise ValueError(f"Missing prior SET_STATE for {kind}")
            item = replace(
                item,
                peers=((state["dx"], state["dy"]),),
                size=state["num_bytes"] or item.size,
            )
        items.append(item)
    if not items:
        raise ValueError("No payload commands")
    if any(t.size <= 0 or not t.source or not t.destinations for t in items):
        raise ValueError(
            "Missing payload size or endpoints, including unresolved stateful commands"
        )
    if any(
        not (0 <= x < chip.width and 0 <= y < chip.height)
        for t in items
        for x, y in (t.source, *t.destinations)
    ):
        raise ValueError("Command outside captured chip")
    if any(row.get("dst_device_id", 0) != 0 or "fabric_send" in row for row in rows):
        raise ValueError("Multi-chip NoC traces are unsupported")
    return items


def reconcile(data, chip, items, cycles):
    info = data["common_info"]
    if (
        info["version"] != "1.0.0"
        or info["arch"] != "blackhole"
        or info["cycles_per_timestep"] != cycles
        or info["congestion_model_name"] != "fast"
        or (info["num_cols"], info["num_rows"]) != (chip.width, chip.height)
    ):
        raise ValueError(
            "TT-NPE timeline settings or topology differ from the requested simulation"
        )
    # For single-chip traces NPE assigns IDs in file order, then emits them in hash order.
    transfers = sorted(data["noc_transfers"], key=lambda t: t["id"])
    if [t["id"] for t in transfers] != list(range(len(items))):
        raise ValueError(
            f"TT-NPE transfer IDs differ: {len(transfers)} simulated / {len(items)} recorded"
        )
    mismatches = Counter()
    # Explorer assigns command indices in stable issue order.
    for index, sim in enumerate(sorted(transfers, key=lambda t: items[t["id"]].timestamp)):
        sim["command_index"] = index
        sim["issue_tick"] = items[sim["id"]].timestamp
    for cmd, sim in zip(items, transfers, strict=True):
        (route,) = sim["route"]
        if sim["total_bytes"] != cmd.size or sim["noc_event_type"] != cmd.kind:
            raise ValueError(f"TT-NPE payload or operation differs at command {sim['id']}")
        if (
            route["noc_type"] != f"NOC{cmd.noc}"
            or _point(sim["src"]) != cmd.source
            or set(map(_point, sim["dst"])) != set(cmd.destinations)
        ):
            raise ValueError(f"TT-NPE endpoints or network differ at command {sim['id']}")
        if not 0 <= sim["start_cycle"] < sim["end_cycle"]:
            raise ValueError(f"Invalid TT-NPE cycle interval at command {sim['id']}")
        expected = payload_route(chip.width, chip.height, cmd.noc, cmd.source, cmd.destinations)
        simulated = {link(chip, e) for e in route["links"] if not e[3].endswith(("_IN", "_OUT"))}
        if simulated != set(expected):
            mismatches[cmd.kind] += 1
    if mismatches:
        raise ValueError(f"TT-NPE routes differ from Explorer: {dict(mismatches)}")
    frames = data["timestep_data"]
    # At this pin finishSimulation may append a zero-initialised padding frame.
    if frames and frames[-1]["start_cycle"] == frames[-1]["end_cycle"] == 0:
        frames.pop()
    active = set()
    for i, frame in enumerate(frames):
        if (frame["start_cycle"], frame["end_cycle"]) != (i * cycles, (i + 1) * cycles):
            raise ValueError("Non-contiguous TT-NPE timesteps")
        peak = 0.0
        for entry in frame["link_demand"]:
            if (
                len(entry) != 5
                or entry[0] != 0
                or not (0 <= entry[1] < chip.height and 0 <= entry[2] < chip.width)
                or not entry[3].startswith(("NOC0_", "NOC1_"))
                or not math.isfinite(entry[4])
                or entry[4] < 0
            ):
                raise ValueError("Invalid TT-NPE link demand")
            if not entry[3].endswith(("_IN", "_OUT")):
                link(chip, entry)
                peak = max(peak, entry[4])
        frame["peak_link_bytes_per_cycle"] = peak
        frame["active_count"] = len(frame["active_transfers"])
        active.update(frame["active_transfers"])
    end = max(t["end_cycle"] for t in transfers)
    if active != set(range(len(items))) or end > len(frames) * cycles:
        raise ValueError(
            f"Incomplete TT-NPE transfer coverage: {len(active)}/{len(items)} active, "
            f"last frame ends at {len(frames) * cycles}, last completion at {end}"
        )
    return {
        "transfers": len(items),
        "payload_bytes": sum(t.size for t in items),
        "stateful_transfers": sum("WITH_STATE" in t.kind for t in items),
        "matched_routes": len(items),
        "first_cycle": min(t["start_cycle"] for t in transfers),
        "end_cycle": end,
        "timesteps": len(frames),
        "peak_active": max(len(f["active_transfers"]) for f in frames),
    }
