"""Rebuild attribution tables and a human-readable report from a run directory."""

import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from tt_memory import allocations, tensor_rows
from tt_trace.artifacts import load, save, step_counts
from tt_trace.benchmarks import measurements
from tt_trace.noc import summarize
from tt_trace.traces import lowering, read_trace
from tt_trace.worker_log import read_worker_log

from .compare import compare, comparison_table


def failure(run):
    return read_worker_log(run).error


def callsite(node):
    match = re.search(r'File "([^"]+)", line (\d+)', node.get("source") or "")
    return f"{Path(match[1]).name}:{match[2]}" if match else "—"


def breakdown(events, by_event):
    groups = defaultdict(Counter)
    for event in events:
        modules = {link["module"] for link in by_event[event["id"]]}
        group = ", ".join(sorted(modules)) or event["attribution"]
        counts = groups[event["step"], event["phase"], group]
        counts["events"] += 1
        if event.get("program_cache_hit") is True:
            counts["hits"] += 1
        if event.get("program_cache_hit") is not None:
            counts["known"] += 1
        if re.search(
            "tilize|permute|reshard|transpose|copy|reshape", event["operation"], re.IGNORECASE
        ):
            counts["layout"] += 1
    return [
        {
            "step": step,
            "phase": phase,
            "group": group,
            "events": counts["events"],
            "layout": counts["layout"],
            "cache_hits": counts["hits"],
            "cache_known": counts["known"],
        }
        for (step, phase, group), counts in groups.items()
    ]


def kernel_index(events, by_event):
    """Group kernel metadata by compiled name; keep every invocation distinct."""
    kernels = {}
    for event in events:
        info = event.get("kernel_info") or {}
        for kind in ("compute_kernels", "datamovement_kernels"):
            for kernel in info.get(kind, []):
                key = (kind, kernel.get("name"), kernel.get("source"))
                record = kernels.setdefault(key, {**kernel, "kind": kind, "uses": []})
                record["uses"].append(
                    {
                        "event_id": event["id"],
                        "dispatch_id": event["dispatch_id"],
                        "step": event["step"],
                        "phase": event["phase"],
                        "modules": sorted({a["module"] for a in by_event[event["id"]]}),
                    }
                )
    return list(kernels.values())


def report(run):
    cfg = load(run / "manifest.json")
    if cfg.get("stage") == "setup":
        raise ValueError(f"Capture stopped during setup: {cfg['error']}")
    out = run / "reports"
    out.mkdir(exist_ok=True)
    warmup, measured, _ = step_counts(cfg)
    result = compare(run)
    save(out / "comparison.json", result)
    mock = []
    events, runtime, links, nodes = read_trace(run, cfg, mock_events=mock)
    # The coordinator keeps the run active until this report is published.
    if cfg.pop("stage", None) == "report":
        if not events and not cfg.get("error"):
            cfg["error"] = (
                "No device records. Check logs/tracy.log and run tt-profile build tracy."
                if cfg["backend"] == "ttsim"
                else "No CPU operations recorded."
            )
        cfg["status"] = "failed" if cfg.get("error") else "completed"
    save(out / "events.json", events)
    save(out / "associations.json", links)
    save(out / "runtime.json", runtime)
    ir = lowering(run)
    save(out / "lowering.json", ir)
    by_event = defaultdict(list)
    for link in links:
        by_event[link["event_id"]].append(link)
    counts = Counter(e["attribution"] for e in events)
    groups = breakdown(events, by_event)
    save(out / "groups.json", groups)
    cpu = cfg["backend"] == "cpu"
    traffic = []
    shape = "×".join(map(str, cfg.get("input_shape", [cfg["size"], cfg["size"]])))
    label = "AOT node invocations" if cpu else "TT device dispatch records"
    lines = [
        f"# {cfg['experiment']} · {cfg['backend']} · {cfg['run_id']}",
        "",
        (
            f"Execution: **{cfg['status']}** · CPU comparison: **{'pass' if result['pass'] else 'failed'}** · "
            f"{cfg['precision']} · {shape} · "
            f"batch {cfg.get('batch_size', 1)} · seed {cfg['seed']} · "
            f"backward: {cfg.get('backward', 'native')}"
        ),
        "",
        (
            "[Manifest](../manifest.json) · [Graphs](../graphs/) · [Worker log](../logs/worker.log) · "
            "[Events](events.json) · [Associations](associations.json) · [IR locations](lowering.json)"
        ),
        "",
    ]
    for repo, info in cfg.get("provenance", {}).get("repositories", {}).items():
        lines.append(f"- {repo}: `{info['commit']}`{' (dirty)' if info['dirty'] else ''}")
    lines.extend(
        [
            "",
            f"Warm-up: {warmup} · measured steps: {measured}",
            "",
        ]
    )
    if cfg.get("error"):
        lines.extend([f"Failure: {cfg['error']}", ""])
    if not cpu:
        save(out / "mock_dispatches.json", mock)
        if mock:
            lines.extend(
                [
                    (
                        f"Excluded {len(mock)} [compiler mock dispatches](mock_dispatches.json) "
                        "from execution counts and performance metrics."
                    ),
                    "",
                ]
            )
        if cfg.get("noc") or (run / "traces/noc").is_dir():
            traffic = summarize(run, events)
            save(out / "noc.json", traffic)
            commands = sum(entry["transfers"] for entry in traffic)
            rates = sum(bool(entry["ticks"]) for entry in traffic)
            shared = sum(
                any(link["flows"] > 1 for link in entry["modeled_links"]) for entry in traffic
            )
            lines.extend(
                [
                    (
                        f"[NoC data sources and rates](noc.json): {commands:,} payload commands in "
                        f"{len(traffic)}/{len(events)} dispatches. {rates} dispatches have a complete "
                        "kernel span for bytes per simulator tick."
                    ),
                    "",
                    (
                        f"{shared} dispatches contain multiple source/destination flows on at least "
                        "one modeled directional link. This indicates shared use; timing overlap "
                        "and congestion are unknown."
                    ),
                    "",
                ]
            )
        kernels = kernel_index(events, by_event)
        save(out / "kernels.json", kernels)
        lines.extend(
            [
                (
                    f"TT-XLA mode: `{cfg['tt_mode']}`. Phase times measure host execution. "
                    "Recorded kernel spans use simulator cycles."
                ),
                "",
            ]
        )
        if (run / "traces/messages.csv").is_file():
            lines.extend(
                [
                    "[Raw Tracy messages](../traces/messages.csv) · [Runtime locations](runtime.json)",
                    "",
                ]
            )
        if (run / "generated/inspector/kernels.yaml").is_file():
            lines.extend(["[Kernel inventory](../generated/inspector/kernels.yaml)", ""])
        if kernels:
            lines.extend(["[Kernel sources and dispatch IDs](kernels.json)", ""])
            for kernel in kernels:
                modules = {m for use in kernel["uses"] for m in use["modules"]}
                if kernel["kind"] == "compute_kernels" and len(modules) > 1:
                    lines.append(
                        f"- `{kernel['name']}` appears in {len(kernel['uses'])} dispatches "
                        f"across {', '.join(sorted(modules))}."
                    )
            lines.append("")
        if any(r["relu_config"] for r in ir):
            lines.extend(
                [
                    (
                        "TT-NN IR specifies a ReLU activation on a convolution. "
                        "Dispatch associations use only the source markers retained at runtime."
                    ),
                    "",
                ]
            )
        if any(
            e["operation"] == "MatmulDeviceOperation" and e["phase"] == "forward" for e in events
        ):
            lines.extend(["The forward trace includes TT-NN matmul dispatches.", ""])
        fallbacks = run / "traces/fallbacks.json"
        lines.extend(
            [
                f"Reported XLA fallbacks: `{load(fallbacks) if fallbacks.exists() else 'unavailable'}`.",
                "",
            ]
        )
    phases = run / "traces/phases.jsonl"
    if phases.exists():
        lines.extend(
            [
                "## Synchronised host execution",
                "",
                "| Step | Phase | Wall time (ms) |",
                "|---|---|---:|",
            ]
        )
        for record in phases.read_text().splitlines():
            phase = json.loads(record)
            lines.append(
                f"| {phase['step']} | {phase['phase']} | "
                f"{phase['synchronised_host_ns'] / 1e6:.3f} |"
            )
    lines.extend(
        [
            "",
            "## Attribution",
            "",
            (
                f"{len(events)} {label} = {counts['source']} source-attributed + "
                f"{counts['compiler_generated']} compiler-generated + {counts['unresolved']} unresolved."
            ),
            "",
            (
                "Each execution counts once. Layout counts include views and copies by operation name. "
                "Cache hits use only records with an explicit flag."
            ),
            "",
            "| Step | Phase | Module(s) | Events | Layout | Cache hits / known |",
            "|---|---|---|---|---|---|",
        ]
    )
    for group in groups:
        cache = f"{group['cache_hits']}/{group['cache_known']}" if group["cache_known"] else "—"
        lines.append(
            f"| {group['step']} | {group['phase']} | {group['group']} | "
            f"{group['events']} | {group['layout']} | {cache} |"
        )
    lines.extend(
        [
            "",
            "## Numerical checks",
            "",
            comparison_table(result),
            "",
            "## Executions",
            "",
            "| Step | Phase | Module(s) | Source | Gradient | Operation | Call | Cache hit |",
            "|---|---|---|---|---|---|---|---|",
        ]
    )
    for e in events:
        matches = by_event[e["id"]]
        modules = ", ".join(sorted({a["module"] for a in matches})) or e["attribution"]
        sites = ", ".join(sorted({callsite(nodes[a["node_id"]]) for a in matches}))
        roles = ", ".join(sorted({a["role"] for a in matches if a["role"]}))
        call = e.get("dispatch_id", e["id"].split(":")[-1])
        lines.append(
            f"| {e['step']} | {e['phase']} | {modules} | {sites} | {roles} | "
            f"{e['operation']} | {call} | {e.get('program_cache_hit', '—')} |"
        )
    if counts["unresolved"]:
        lines.extend(["", "### Unresolved executions", ""])
        lines.extend(
            f"- `{e['id']}` (call {e.get('dispatch_id', '—')}): {e['reason']}"
            for e in events
            if e["attribution"] == "unresolved"
        )
    if not events:
        lines.extend(["", "No execution records were captured. Attribution is unavailable."])
    lines.append("")
    (out / "summary.md").write_text("\n".join(lines))
    summary = {"events": len(events), "attribution": dict(counts), "numeric_pass": result["pass"]}
    if not cpu:
        summary["mock_dispatches"] = len(mock)
    pools = allocations(run / "traces/allocations.csv", cfg.get("mock_meshes", []))

    def sizes(event):
        tensors = [
            t
            for key in ("input", "optional_input", "output")
            for t in tensor_rows(key, event.get(f"{key}_tensors"))
        ]
        if tensors and all(t.size() is not None and t.size(True) is not None for t in tensors):
            return sum(t.size() for t in tensors), sum(t.size(True) for t in tensors)

    cfg["benchmark"] = measurements(run, cfg, events, traffic, pools, sizes)
    fallbacks = run / "traces/fallbacks.json"
    cfg["fallbacks"] = load(fallbacks) if fallbacks.is_file() else None
    cfg.update(summary)
    save(run / "manifest.json", cfg)
    return summary


if __name__ == "__main__":
    import sys

    report(Path(sys.argv[1]))
