"""Portable optimization report built from an offline run, without Qt."""

import csv
import json
from bisect import bisect_left
from dataclasses import asdict
from io import TextIOWrapper
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZIP_DEFLATED, ZipFile

from tt_trace.artifacts import run_id
from tt_trace.benchmarks import host_times

from .data import dependency_graph, short_op
from .flows import group_flows
from .map_metrics import METRICS, TILE_METRICS, distance
from .path_data import MODES, path_rows, spans

NOTES = [
    "Totals sum known values only. Nulls and blank CSV cells mean unavailable.",
    "Cycles sum complete simulated dispatch spans, including any overlap. They are not wall time.",
    "Gaps use the previous dispatch on the same device before filtering. A gap does not prove idle time.",
    "MOp estimates logical work (two ops per multiply-add). Ratios use calls with both measurements.",
    "NoC payload counts multicast once. Rates use BRISC/NCRISC ticks. Modeled shared hops do not prove contention.",
    "Link pressure compares modeled demand with link_capacity_bpt. It cannot establish stalls.",
    "Tile noc_link, noc_pair and noc_tile metrics contain [NoC 0, NoC 1, NoC 0 minus NoC 1].",
    "For total transport cost, sum byte_hops over transfers. A command can span many links and receivers.",
    "Core percentage measures Tensix participation. Padding is extra bytes relative to logical I/O, including views.",
    "Kernel rows describe enclosing dispatches and can overlap. A multi-layer call has one combined layer label.",
    "Graph definitions and memory pool peaks describe the whole run. Selected calls identify their graph origins.",
    "Filtered memory records include buffers live at selected calls. Peak live is the largest sampled total across pools.",
    "Whole-phase host times include all work in that pass, even for a filtered selection.",
]


def dataflow(run, indices):
    runtime = {}
    for i in indices:
        index = run.events[i].get("runtime_index")
        if isinstance(index, int) and 0 <= index < len(run.runtime_records):
            runtime[index] = run.runtime_records[index]
    return {
        "nodes": run.nodes,
        "lowering": run.ir,
        "ir_dependencies": {
            file: [
                {
                    "key": v.key,
                    "operation": v.stage.title,
                    "parents": v.parents,
                    "markers": v.markers,
                }
                for v in dependency_graph(run, file)
            ]
            for file in sorted({op["file"] for op in run.ir})
        },
        "runtime": runtime,
        "events": [run.events[i] for i in indices],
        "associations": [a for i in indices for a in run.links[run.events[i]["id"]]],
    }


def op_path(run, indices):
    """Export every stage independently of pane visibility and local zoom."""
    for mode in MODES:
        _, rows = path_rows(run, indices, None, "model", mode)
        for name, blocks in rows.items():
            for block, start, width in spans(name, blocks):
                yield {
                    "mode": mode,
                    "row": name,
                    "stage": block.stage.name,
                    "title": block.stage.title,
                    "detail": block.stage.detail,
                    "start": start,
                    "width": width,
                    "calls": len(block.indices),
                    "event_ids": [run.events[i]["id"] for i in block.indices],
                }


def transfers(run, indices):
    for i in indices:
        row = run.stats.rows[i]
        group = run.traffic.get((row["device"], row["dispatch_id"]))
        if group:
            for n, t in enumerate(group.transfers):
                mean, hops = distance(run.chip, t)
                yield {
                    "event_id": row["event_id"],
                    "device": row["device"],
                    "dispatch_id": row["dispatch_id"],
                    "command": n,
                    "timestamp": t.timestamp,
                    "noc": t.noc,
                    "kind": t.kind,
                    "bytes": t.size,
                    "issuer": t.issuer,
                    "proc": t.proc,
                    "source": t.source,
                    "destinations": t.destinations,
                    "vc": t.vc,
                    "src_addr": t.src_addr,
                    "dst_addr": t.dst_addr,
                    "distance_hops": mean,
                    "route_hops": hops,
                    "byte_hops": t.size * hops if hops is not None else None,
                }


def flows(run, indices):
    for i in indices:
        row = run.stats.rows[i]
        group = run.traffic.get((row["device"], row["dispatch_id"]))
        if not group:
            continue
        for flow in group_flows(run.chip, group.transfers):
            yield {
                "event_id": row["event_id"],
                "device": row["device"],
                "dispatch_id": row["dispatch_id"],
                "noc": flow.noc,
                "source": flow.source,
                "destinations": flow.targets,
                "direction": flow.direction,
                "commands": len(flow.commands),
                "bytes": flow.size,
                "route_hops": flow.route_hops,
            }


def map_rows(run, indices, domain):
    for i in indices:
        row = run.stats.rows[i]
        identity = {key: row[key] for key in ("event_id", "device", "dispatch_id")}
        data = run.stats.chip_metrics(i)
        if domain == "tiles":
            for tile in data.tile_rows():
                yield {**identity, "kind": run.chip.tiles[tile["xy"]], **tile}
        else:
            for (source, target, noc), metrics in data.pairs.items():
                yield {**identity, "noc": noc, "from": source, "to": target, **metrics}


def memory(run, indices):
    times = sorted(t for i in indices if (t := run.events[i].get("tracy_ns")) is not None)
    for name, pool in run.pools.items():
        for block in pool.records:
            if len(indices) != len(run.events):
                pos = bisect_left(times, block.start)
                if pos == len(times) or (block.end >= 0 and block.end <= times[pos]):
                    continue
            yield {
                "pool": name,
                "address": block.address,
                "bytes": block.size,
                "alloc_ns": block.start,
                "free_ns": block.end,
                "run_peak_bytes": pool.peak,
            }


def summary(report):
    totals = report["totals"]
    meta = report["manifest"]

    def fmt(value):
        if value is None:
            return "—"
        return f"{value:,}" if isinstance(value, int) else f"{value:,.5g}"

    lines = [
        f"# {meta['experiment']} · {report['run_id']} · {meta['backend']}",
        "",
        f"Execution: {meta['status']} · Run comparison passed: {meta.get('numeric_pass', 'unavailable')}",
        "",
        *([f"Failure: {meta['error']}", ""] if meta.get("error") else []),
        *(
            [f"Excluded {meta['mock_dispatches']} compiler mock dispatches.", ""]
            if meta.get("mock_dispatches")
            else []
        ),
        f"{totals['calls']} of {report['run_calls']} calls selected.",
        "",
        "| Metric | Total | Calls measured |",
        "|---|---:|---:|",
        (
            f"| CPU time (ns) | {fmt(totals['host_ns'])} | {totals['host_calls']} |"
            if meta["backend"] == "cpu"
            else f"| Simulated cycles | {fmt(totals['cycles'])} | {totals['timed_calls']} |"
        ),
        f"| Estimated MOp | {fmt(totals['mops'])} | {totals['compute_calls']} |",
        f"| NoC payload (bytes) | {fmt(totals['payload_bytes'])} | {totals['traffic_calls']} |",
        f"| Logical I/O (bytes) | {fmt(totals['logical_bytes'])} | {totals['tensor_calls']} |",
        "",
        "## Observations",
        "",
        *(f"- {n['message']}" for n in report["observations"]),
    ]
    if not report["observations"]:
        lines.append("No observations for this selection.")
    for key, title in (
        ("cycles", "simulated cycles"),
        ("host_ns", "CPU time (ns)"),
        ("payload_bytes", "NoC payload (bytes)"),
        ("padded_bytes", "padded I/O (bytes)"),
    ):
        groups = [g for g in report["hotspots"] if g[key] is not None]
        if groups:
            lines.extend(
                [
                    "",
                    f"## Top groups by {title}",
                    "",
                    "| Layer | Phase | Operation | Calls | Value |",
                    "|---|---|---|---:|---:|",
                ]
            )
            for g in sorted(groups, key=lambda x: -x[key])[:10]:
                lines.append(
                    f"| {g['layer']} | {g['phase']} | {short_op(g['operation'])} | "
                    f"{g['calls']} | {fmt(g[key])} |"
                )
    lines.extend(["", "## Interpretation", "", *(f"- {note}" for note in NOTES)])
    return "\n".join(lines) + "\n"


def encode(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def write_csv(archive, name, rows, fields):
    with (
        archive.open(f"{name}.csv", "w", force_zip64=True) as raw,
        TextIOWrapper(raw, "utf-8", newline="") as stream,
    ):
        writer = csv.writer(stream)
        writer.writerow(fields)
        for row in rows:
            writer.writerow(
                encode(v) if isinstance(v, (tuple, list, dict)) else v
                for v in (row[k] for k in fields)
            )


def write_report(archive, run, indices, clock):
    report = run.stats.selection(indices)
    tables = ("operations", "steps", "phases", "layers", "by_operation", "hotspots", "kernels")
    selected = {(r["step"], r["phase"]) for r in report["operations"]}
    host = host_times(run.path)
    for row in report["phases"]:
        row["whole_phase_host_ns"] = host.get((row["step"], row["phase"]))
    for row in report["operations"]:
        rate = row["bytes_per_tick"]
        row["estimated_gb_s"] = rate * clock / 1000 if clock and rate is not None else None
    chip = run.chip
    if chip:
        report["topology"] = {
            "arch": chip.arch,
            "width": chip.width,
            "height": chip.height,
            "worker_l1_bytes": chip.l1,
            "dram_bank_bytes": chip.dram,
            "tiles": [
                {"xy": xy, "kind": kind, "dram_channel": chip.bank.get(xy)}
                for xy, kind in chip.tiles.items()
            ],
        }
    report["noc"] = []
    for row in report["operations"]:
        group = run.traffic.get((row["device"], row["dispatch_id"]))
        if group:
            report["noc"].append(
                {
                    "event_id": row["event_id"],
                    **group.summary(),
                    "active_tiles": [
                        {"xy": xy, "processors": sorted(procs)} for xy, procs in group.cores.items()
                    ],
                }
            )
    report.update(
        format_version=1,
        run_id=run_id(run.path),
        manifest=run.meta,
        run_calls=len(run.events),
        clock_mhz=clock,
        link_capacity_bpt=run.link_capacity,
        notes=NOTES,
        topology_captured=run.chip.captured if run.chip else None,
        run_peak_bytes={name: pool.peak for name, pool in run.pools.items()},
        checks=[
            c
            for c in run.checks
            if len(indices) == len(run.events)
            or any(c.get("step") == s and c.get("phase", p) == p for s, p in selected)
        ],
        dataflow=dataflow(run, indices),
        tensors=[
            {
                "event_id": run.events[i]["id"],
                **asdict(t),
                "logical_bytes": t.size(),
                "padded_bytes": t.size(True),
            }
            for i in indices
            for t in run.tensors[i]
        ],
    )
    archive.writestr("summary.md", summary(report))
    archive.writestr("dataflow.json", encode(report["dataflow"]))
    if run.meta.get("benchmark"):
        # The benchmark is whole-run context, independent of operation filtering.
        from .history import Entry, history_rows

        entry = Entry(run.path, run.meta, {run.meta["experiment"]: (run.path, run.meta)})
        rows = list(history_rows([entry]))
        report["benchmarks"] = rows
        write_csv(archive, "benchmarks", rows, rows[0].keys())
        samples = run.meta["benchmark"]["samples"]
        if samples:
            write_csv(archive, "samples", samples, samples[0].keys())
    totals = {"run_calls": report["run_calls"], **report["totals"]}
    write_csv(archive, "totals", [totals], totals.keys())
    for name in tables:
        if report[name]:
            fields = report[name][0].keys()
        elif name == "operations":
            fields = (
                [
                    *run.stats.rows[0],
                    "cycle_pct",
                    "busiest_link_bpt",
                    "shared_links",
                    "noc0_peak_pressure_pct",
                    "noc1_peak_pressure_pct",
                    "estimated_gb_s",
                ]
                if run.events
                else ["event_id"]
            )
        else:
            fields = [
                *{
                    "kernels": ["kind", "kernel", "source"],
                    "steps": ["step"],
                    "phases": ["step", "phase", "whole_phase_host_ns"],
                    "layers": ["layer"],
                    "by_operation": ["operation"],
                    "hotspots": ["layer", "phase", "operation"],
                }[name],
                *report["totals"],
            ]
        write_csv(archive, name, report[name], fields)
    write_csv(
        archive,
        "tensors",
        report["tensors"],
        [
            "event_id",
            "label",
            "dtype",
            "shape",
            "padded",
            "placement",
            "logical_bytes",
            "padded_bytes",
        ],
    )
    # Stream large command lists twice to avoid retaining a second copy of the trace.
    metrics = "bytes bytes_per_tick commands flows shared uniform link_capacity_bpt " + " ".join(
        key for key in METRICS if key not in ("bytes", "bytes_per_tick", "commands", "flows")
    )
    streams = {
        "op_path": (
            lambda: op_path(run, indices),
            "mode row stage title detail start width calls event_ids",
        ),
        "transfers": (
            lambda: transfers(run, indices),
            "event_id device dispatch_id command timestamp noc kind bytes issuer proc source destinations vc src_addr dst_addr distance_hops route_hops byte_hops",
        ),
        "flows": (
            lambda: flows(run, indices),
            "event_id device dispatch_id noc source destinations direction commands bytes route_hops",
        ),
        "links": (
            lambda: (link for i in indices for link in run.stats.links(i)),
            f"event_id device dispatch_id noc from to wrap {metrics}",
        ),
        "endpoint_pairs": (
            lambda: map_rows(run, indices, "pairs"),
            f"event_id device dispatch_id noc from to {metrics}",
        ),
        "tiles": (
            lambda: map_rows(run, indices, "tiles"),
            "event_id device dispatch_id xy kind peak_link peak_pair noc_link noc_pair noc_tile "
            + " ".join(TILE_METRICS),
        ),
        "memory": (
            lambda: memory(run, indices),
            "pool address bytes alloc_ns free_ns run_peak_bytes",
        ),
    }
    for name, (rows, fields) in streams.items():
        write_csv(archive, name, rows(), fields.split())
    with (
        archive.open("report.json", "w", force_zip64=True) as raw,
        TextIOWrapper(raw, "utf-8") as stream,
    ):
        stream.write(encode(report)[:-1])
        for name, (rows, _) in streams.items():
            stream.write(f',"{name}":[')
            for n, row in enumerate(rows()):
                if n:
                    stream.write(",")
                stream.write(encode(row))
            stream.write("]")
        stream.write("}\n")


def export_run(run, destination, indices=None, clock=None):
    """Replace the destination only after the entire archive has been written."""
    destination = Path(destination)
    if destination.suffix.lower() != ".zip":
        raise ValueError("Export filename must end in .zip")
    indices = list(range(len(run.events))) if indices is None else list(indices)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=destination.parent, delete=False) as file:
        temp = Path(file.name)
    try:
        with ZipFile(temp, "w", compression=ZIP_DEFLATED) as archive:
            write_report(archive, run, indices, clock or run.clock)
        temp.replace(destination)
    finally:
        temp.unlink(missing_ok=True)
