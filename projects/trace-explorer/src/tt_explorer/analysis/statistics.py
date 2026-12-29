"""Shared, Qt-free measurements for the timeline, inspector and optimization reports."""

from collections import defaultdict
from functools import lru_cache

from tt_explorer.analysis.metrics import compute_ops
from tt_explorer.analysis.operations import kernels, short_op, size_text
from tt_trace.traffic import TILE_METRICS, core_usage, measure, transfer_bytes


def ratio(numerator, denominator):
    return numerator / denominator if numerator is not None and denominator else None


def known_sum(values):
    known = [v for v in values if v is not None]
    return sum(known) if known else None


def paired_ratio(rows, denominator):
    pairs = [r for r in rows if r["ops"] is not None and r[denominator] is not None]
    return ratio(sum(r["ops"] for r in pairs), sum(r[denominator] for r in pairs)), len(pairs)


def aggregate(rows, total_cycles=None):
    """Sum known measurements, with explicit coverage and matched denominators."""
    totals = {
        key: known_sum(r[key] for r in rows)
        for key in (
            "cycles",
            "host_ns",
            "gap_cycles",
            "ops",
            "read_bytes",
            "write_bytes",
            "payload_bytes",
            "logical_bytes",
            "padded_bytes",
            "padding_bytes",
            "noc0_bytes",
            "noc1_bytes",
            "transfer_count",
        )
    }
    cycles, ops = totals["cycles"], totals["ops"]
    if total_cycles is None:
        total_cycles = cycles
    throughput, throughput_calls = paired_ratio(rows, "cycles")
    intensity, intensity_calls = paired_ratio(rows, "payload_bytes")
    return {
        "calls": len(rows),
        "timed_calls": sum(r["cycles"] is not None for r in rows),
        "host_calls": sum(r["host_ns"] is not None for r in rows),
        "compute_calls": sum(r["ops"] is not None for r in rows),
        "traffic_calls": sum(r["payload_bytes"] is not None for r in rows),
        "tensor_calls": sum(r["logical_bytes"] is not None for r in rows),
        "core_calls": sum(r["core_pct"] is not None for r in rows),
        "throughput_calls": throughput_calls,
        "intensity_calls": intensity_calls,
        **totals,
        "cycle_pct": ratio(100 * cycles, total_cycles) if cycles is not None else None,
        "mops": ops / 1e6 if ops is not None else None,
        "ops_per_cycle": throughput,
        "ops_per_byte": intensity,
        "padding_pct": 100 * totals["padding_bytes"] / totals["logical_bytes"]
        if totals["logical_bytes"]
        else None,
        "core_pct": ratio(
            known_sum(100 * r["active_cores"] for r in rows if r["active_cores"] is not None),
            known_sum(r["total_cores"] for r in rows),
        ),
        "peak_live_bytes": max(
            (r["live_bytes"] for r in rows if r["live_bytes"] is not None), default=None
        ),
        "event_ids": [r["event_id"] for r in rows],
    }


class Statistics:
    def __init__(self, run):
        self.run = run
        self._full_map = lru_cache(maxsize=64)(self._measure)
        self._volumes = {}
        self._peaks = {}
        self.rows = []
        previous = {}
        for i, event in enumerate(run.events):
            device = event.get("device")
            span = run.cycles[i]
            # Filtering must never turn hidden work into an apparent idle gap.
            end = previous.get(device)
            gap = span.start - end if span and end is not None and span.start >= end else None
            previous[device] = span.end if span else None
            cycles = span.duration if span else None
            group = run.traffic.get((device, event.get("dispatch_id")))
            usage = core_usage(run.chip, group)
            reads, writes = transfer_bytes(group.transfers) if group else (None, None)
            payload = reads + writes if group else None
            ticks = group.ticks if group else None
            noc0 = sum(t.size for t in group.transfers if t.noc == 0) if group else None
            noc1 = payload - noc0 if group else None
            ops = compute_ops(event, run.tensors[i])
            logical, padded = run.volume(i), run.volume(i, True)
            padding = padded - logical if logical is not None and padded is not None else None
            live = {k: pool.live(event.get("tracy_ns")) for k, pool in run.pools.items()}
            self.rows.append(
                {
                    "number": i + 1,
                    "event_id": event["id"],
                    "step": event["step"],
                    "phase": event["phase"],
                    "device": device,
                    "dispatch_id": event.get("dispatch_id"),
                    "operation": event["operation"],
                    "layer": " + ".join(run.modules[i]) or event["attribution"],
                    "roles": list(
                        dict.fromkeys(a["role"] for a in run.links[event["id"]] if a.get("role"))
                    ),
                    "attribution": event["attribution"],
                    "runtime_index": event.get("runtime_index"),
                    "runtime_operation": run.runtime[i].title if i in run.runtime else None,
                    "program_hash": event.get("program_hash"),
                    "program_cache_hit": event.get("program_cache_hit"),
                    "host_ns": event.get("host_ns"),
                    "tracy_ns": event.get("tracy_ns"),
                    "start_cycle": span.start if span else None,
                    "end_cycle": span.end if span else None,
                    "cycles": cycles,
                    "gap_cycles": gap,
                    "ops": ops,
                    "mops": ops / 1e6 if ops is not None else None,
                    "ops_per_cycle": ratio(ops, cycles),
                    "ops_per_byte": ratio(ops, payload),
                    "read_bytes": reads,
                    "write_bytes": writes,
                    "payload_bytes": payload,
                    "noc_ticks": ticks,
                    "bytes_per_tick": ratio(payload, ticks),
                    "noc0_bytes": noc0,
                    "noc1_bytes": noc1,
                    "noc0_bytes_per_tick": ratio(noc0, ticks),
                    "noc1_bytes_per_tick": ratio(noc1, ticks),
                    "transfer_count": len(group.transfers) if group else None,
                    "active_cores": usage[0] if usage else None,
                    "total_cores": usage[1] if usage else None,
                    "core_pct": 100 * usage[0] / usage[1] if usage else None,
                    "logical_bytes": logical,
                    "padded_bytes": padded,
                    "padding_bytes": padding,
                    "padding_pct": 100 * padding / logical
                    if logical and padding is not None
                    else None,
                    "live_by_pool": live,
                    "live_bytes": known_sum(live.values()),
                }
            )

    def chip_metrics(self, i, transfers=None):
        """Cache complete dispatches only; pane-local selections are independent."""
        return self._full_map(i) if transfers is None else self._measure(i, transfers)

    def _measure(self, i, transfers=None):
        row = self.rows[i]
        group = self.run.traffic.get((row["device"], row["dispatch_id"]))
        commands = transfers if transfers is not None else group.transfers if group else ()
        data = measure(self.run.chip, group, commands, self.run.link_capacity)
        if self.run.chip:
            for (device, point), pool in self.run.core_pools.items():
                if row["device"] == device and self.run.chip.tiles.get(point) == "Tensix":
                    # An allocation trace can be present without NoC instrumentation.
                    if point not in data.tiles:
                        data.tiles[point] = dict.fromkeys(TILE_METRICS)
                    data.tiles[point]["l1_bytes"] = pool.live(row["tracy_ns"])
        if transfers is None:
            self._volumes[i] = {hop: values["bytes"] for hop, values in data.links.items()}
        return data

    def link_history(self, device, link):
        """Keep compact byte totals even after a detailed map leaves the cache."""
        history = {}
        for i, row in enumerate(self.rows):
            if row["device"] != device or (device, row["dispatch_id"]) not in self.run.traffic:
                continue
            if i not in self._volumes:
                self.chip_metrics(i)
            history[i] = self._volumes[i].get(link, 0)
        return history

    def map_maxima(self, indices):
        """Use whole dispatches for stable scales across scrubbing and chip filters."""
        peaks = {}
        for i in indices:
            if i not in self._peaks:
                self._peaks[i] = self.chip_metrics(i).maxima()
            for key, value in self._peaks[i].items():
                peaks[key] = max(peaks.get(key, 0), value)
        return peaks

    def links(self, i):
        row = self.rows[i]
        loads = self.chip_metrics(i).links
        return [
            {
                "event_id": row["event_id"],
                "device": row["device"],
                "dispatch_id": row["dispatch_id"],
                "noc": hop.noc,
                "from": hop.start,
                "to": hop.end,
                "wrap": hop.wraps,
                **values,
            }
            for hop, values in sorted(loads.items(), key=lambda pair: -pair[1]["bytes"])
        ]

    def totals(self, indices):
        """Summarize matching calls without routing links or building performance groups."""
        return aggregate([self.rows[i] for i in indices])

    def selection(self, indices):
        rows = []
        totals = self.totals(indices)
        total = totals["cycles"]
        for i in indices:
            r = self.rows[i]
            links = self.links(i)
            pressure = self.chip_metrics(i).peak_pressure()
            rows.append(
                {
                    **r,
                    "cycle_pct": 100 * r["cycles"] / total
                    if total and r["cycles"] is not None
                    else None,
                    "busiest_link_bpt": links[0]["bytes_per_tick"] if links else None,
                    "shared_links": sum(link["shared"] for link in links) if links else None,
                    "noc0_peak_pressure_pct": pressure[0],
                    "noc1_peak_pressure_pct": pressure[1],
                    "noc0_peak_demand_ratio": pressure[0] / 100
                    if pressure[0] is not None
                    else None,
                    "noc1_peak_demand_ratio": pressure[1] / 100
                    if pressure[1] is not None
                    else None,
                }
            )

        def grouped(*fields):
            groups = defaultdict(list)
            for row in rows:
                groups[tuple(row[k] for k in fields)].append(row)
            return [
                {**dict(zip(fields, key)), **aggregate(members, total)}
                for key, members in groups.items()
            ]

        # One dispatch may contain several kernels. Each gets its enclosing
        # dispatch statistics once; kernel groups must never be added together.
        inventory = defaultdict(list)
        for i, row in zip(indices, rows):
            seen = set()
            for kind, kernel in kernels(self.run.events[i]):
                key = kind, kernel.get("name", ""), kernel.get("source", "")
                if key not in seen:
                    inventory[key].append(row)
                    seen.add(key)
        result = {
            "totals": totals,
            "operations": rows,
            "steps": grouped("step"),
            "phases": grouped("step", "phase"),
            "layers": grouped("layer"),
            "by_operation": grouped("operation"),
            "hotspots": grouped("layer", "phase", "operation"),
            "kernels": [
                {"kind": kind, "kernel": name, "source": source, **aggregate(members, total)}
                for (kind, name, source), members in inventory.items()
            ],
        }
        result["observations"] = observations(result)
        return result


def observations(report):
    """Point to measured extremes. None of these tests establishes a stall."""
    rows = report["operations"]
    notes = []

    def add(row, message):
        notes.append({"event_id": row["event_id"], "message": message})

    if report["totals"]["timed_calls"]:
        missing = [r for r in rows if r["cycles"] is None]
        if missing:
            add(
                missing[0],
                f"{len(missing)} calls lack complete timing; excluded from cycle totals.",
            )
    by_id = {r["event_id"]: r for r in rows}
    layouts = [
        g
        for g in report["hotspots"]
        if g["ops"] == 0
        and g["compute_calls"] == g["calls"]
        and (g["cycles"] or g["payload_bytes"])
    ]
    for group in sorted(
        layouts, key=lambda g: (g["cycles"] or 0, g["payload_bytes"] or 0), reverse=True
    )[:2]:
        target = max((by_id[k] for k in group["event_ids"]), key=lambda r: r["cycles"] or 0)
        cost = (
            f"{group['cycle_pct']:.1f}% of measured cycles"
            if group["cycles"]
            else size_text(group["payload_bytes"])
        )
        add(
            target,
            f"{group['layer']} · {group['phase']} · {short_op(group['operation'])}: "
            f"{group['calls']} calls with zero estimated arithmetic, {cost}.",
        )
    for key, label, unit in (
        ("padding_pct", "Largest padding overhead", "%"),
        ("gap_cycles", "Largest preceding dispatch gap", " cycles"),
        ("shared_links", "Most modeled links shared by multiple flows", " links"),
        ("busiest_link_bpt", "Busiest modeled link", " B/tick"),
    ):
        row = max(rows, key=lambda r: r[key] or 0, default=None)
        if row and row[key]:
            value = f"{row[key]:,.2f}".rstrip("0").rstrip(".")
            add(row, f"{label}: {value}{unit} at #{row['number']}.")
    cores = [r for r in rows if r["core_pct"] is not None]
    if cores:
        row = min(cores, key=lambda r: r["core_pct"])
        if row["core_pct"] < 100:
            add(
                row,
                f"Lowest Tensix participation: {row['active_cores']}/{row['total_cores']} at #{row['number']}.",
            )
    steps = [s for s in report["steps"] if s["timed_calls"] == s["calls"]]
    if len(steps) > 1:
        low, high = min(steps, key=lambda s: s["cycles"]), max(steps, key=lambda s: s["cycles"])
        if high["cycles"] > low["cycles"]:
            add(
                by_id[high["event_ids"][0]],
                f"Step {high['step']} used {high['cycles']:,} cycles vs "
                f"{low['cycles']:,} for step {low['step']} across fully timed steps.",
            )
    return notes
