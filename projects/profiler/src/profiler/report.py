"""Rebuild profiling artifacts and a short capture summary from a run directory."""

import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import NamedTemporaryFile

from tt_memory import allocations, tensor_rows
from tt_trace.artifacts import load, save, step_counts, suite_lock
from tt_trace.benchmarks import measurements, xla_mode_label
from tt_trace.effectiveness import evidence
from tt_trace.noc import iter_summaries, residency_totals
from tt_trace.traces import lowering, read_trace

from .activity import peak_rss, record_peak
from .compare import compare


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


def tensor_sizes(event):
    tensors = [
        t
        for key in ("input", "optional_input", "output")
        for t in tensor_rows(key, event.get(f"{key}_tensors"))
    ]
    if tensors and all(t.size() is not None for t in tensors):
        return sum(t.size() for t in tensors), sum(t.size(True) for t in tensors)


def capture_summary(cfg, traffic):
    """Keep the overview short even for runs with thousands of dispatches."""
    warmup, measured, _ = step_counts(cfg)
    shape = "×".join(map(str, cfg.get("input_shape", [cfg["size"], cfg["size"]])))
    checks = "passed" if cfg["numeric_pass"] else "failed"
    lines = [
        f"# {cfg['experiment']} · {cfg['backend']} · {cfg['run_id']}",
        "",
        f"Execution: **{cfg['status']}** · Numerical checks: **{checks}**",
        "",
        f"- {cfg['precision']} · {shape} · batch {cfg.get('batch_size', 1)} · seed {cfg['seed']}",
        f"- Backward: {cfg.get('backward', 'native')} · warm-up: {warmup} · measured steps: {measured}",
    ]
    if cfg.get("frontend"):
        lines.append(f"- Frontend: {cfg['frontend']} · execution: {cfg['execution']}")
    if mode := xla_mode_label(cfg):
        lines.append(f"- TT-XLA execution mode: {mode}")
    if cfg.get("stack"):
        lines.append(
            f"- Compiler stack: {cfg['stack']} · build: `{cfg['provenance'].get('build_id', 'unknown')}`"
        )
    if cfg.get("frontend") == "crank":
        lines.append("- Crank host timing includes blocking output or gradient readback.")
        stats = cfg.get("compilation", {})
        if "crank_graphs" in stats:
            lines.append(
                f"- Crank graph compilations: {stats['crank_graphs']} requests, "
                f"{stats['crank_cache_hits']} cache hits · {stats['crank_compile_s']:.3f} s"
            )
    if peak := cfg.get("peak_host_rss_bytes"):
        lines.append(f"- Peak host RSS: {peak / 1024**2:.1f} MiB (largest individual stage)")
    if cfg.get("training_quality"):
        lines.append(f"- Training quality (provisional): **{cfg['training_quality']}**")
    for option, label in (("probe_relu", "ReLU"), ("probe_batchnorm", "BatchNorm")):
        if cfg.get(option):
            lines.append(
                f"- {label} probes: `{cfg[option]}` · diagnostic only, excluded from rankings. "
                f"Inspect with `tt-profile analyse {cfg['run_id']} --probes`."
            )
    if packing := cfg.get("input_packing"):
        lines.append(f"- One-time host NHWC packing: {packing['host_ns']:,} ns before upload")
    for repo, info in cfg.get("provenance", {}).get("repositories", {}).items():
        lines.append(f"- {repo}: `{info['commit']}`{' (dirty)' if info['dirty'] else ''}")
    if cfg.get("error"):
        lines.extend(["", f"Failure: {cfg['error']}"])
    if cfg.get("source_changed"):
        lines.extend(["", "Sources changed during capture. Results may be inconsistent."])

    counts = cfg["attribution"]
    lines.extend(["", "## Capture coverage", ""])
    lines.append(
        f"- {cfg['events']} calls: {counts.get('source', 0)} source-attributed, "
        f"{counts.get('compiler_generated', 0)} compiler-generated, "
        f"{counts.get('unresolved', 0)} unresolved"
    )
    artifacts = [
        "[Manifest](../manifest.json)",
        "[Graphs](../graphs/)",
        "[Worker log](../logs/worker.log)",
        "[Numerical checks](comparison.json)",
        "[Events](events.json)",
        "[Associations](associations.json)",
        "[Groups](groups.json)",
        "[Runtime](runtime.json)",
        "[IR locations](lowering.json)",
    ]
    if cfg["backend"] == "ttsim":
        for kind, paths in cfg.get("compiler_artifacts", {}).items():
            if not paths:
                lines.append(f"- Requested {kind}: no files produced")
            for path in paths:
                artifacts.append(f"[{kind}: {path.rsplit('/', 1)[-1]}]({path})")
        lines.append(f"- Compiler mock dispatches excluded: {cfg['mock_dispatches']}")
        if cfg["fallbacks"]:
            lines.append(f"- CPU fallbacks: `{cfg['fallbacks']}`")
        artifacts.extend(["[Kernels](kernels.json)", "[Mock dispatches](mock_dispatches.json)"])
    if traffic is not None:
        timed = sum(bool(row["ticks"]) for row in traffic)
        lines.append(
            f"- NoC records for {len(traffic)}/{cfg['events']} dispatches; "
            f"{timed} with complete timing"
        )
        artifacts.append("[NoC traffic](noc.json)")
    lines.extend(["", "## Artifacts", "", " · ".join(artifacts), ""])
    return "\n".join(lines)


def compiler_artifacts(out, options):
    """Paths are relative to reports/, including on offline replay."""
    patterns = {
        "compiler_perf_metrics": "compiler/estimates*.json",
        "optimizer_decision_trace": "compiler/decisions/*/*_decision_trace.json",
    }
    return {
        key: sorted(str(path.relative_to(out)) for path in out.glob(pattern) if path.is_file())
        for key, pattern in patterns.items()
        if options.get(key)
    }


def write_traffic(run, events):
    """Publish the full NoC report atomically, retaining only measurement inputs."""
    out = run / "reports/noc.json"
    totals = []
    with NamedTemporaryFile(dir=out.parent, mode="w", delete=False) as stream:
        temp = Path(stream.name)
        try:
            stream.write("[")
            for row in iter_summaries(run, events):
                if totals:
                    stream.write(",\n")
                stream.write(json.dumps(row, allow_nan=False))
                totals.append(
                    {
                        k: row[k]
                        for k in (
                            "event_id",
                            "networks",
                            "ticks",
                            "active_cores",
                            "total_cores",
                            "transfers",
                            "residency",
                        )
                    }
                )
            stream.write("]\n")
            stream.close()
            temp.replace(out)
        finally:
            temp.unlink(missing_ok=True)
    return totals


def report(run):
    cfg = load(run / "manifest.json")
    if cfg.get("archive"):
        raise ValueError(
            "Cannot replay an archived capture. Open the saved results or run it again."
        )
    if cfg.get("stage") == "setup":
        raise ValueError(f"Capture stopped during setup: {cfg['error']}")
    out = run / "reports"
    out.mkdir(exist_ok=True)
    result = compare(run)
    save(out / "comparison.json", result)
    mock = []
    events, runtime, links, _ = read_trace(run, cfg, mock_events=mock)
    # The coordinator keeps the run active until this report is published.
    publishing = cfg.pop("stage", None) == "report"
    if publishing:
        cfg.pop("execution_sha256", None)
        if (
            cfg.get("frontend") == "crank"
            and events
            and not any(e["step"] is not None and "dispatch_id" in e for e in events)
            and not cfg.get("error")
        ):
            cfg["error"] = "No TT-Crank dispatches recorded inside a phase. Check Tracy markers."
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
    save(out / "groups.json", breakdown(events, by_event))
    summary = {
        "events": len(events),
        "attribution": dict(Counter(e["attribution"] for e in events)),
        "numeric_pass": result["pass"],
        "training_quality": result["training_quality"],
    }
    traffic = None
    if cfg["backend"] == "ttsim":
        summary["compiler_artifacts"] = compiler_artifacts(out, cfg.get("optimizations", {}))
        summary["mock_dispatches"] = len(mock)
        save(out / "mock_dispatches.json", mock)
        save(out / "kernels.json", kernel_index(events, by_event))
        if cfg.get("noc") or (run / "traces/noc").is_dir():
            traffic = write_traffic(run, events)
            summary["residency_coverage"] = residency_totals(
                (r["residency"] for r in traffic), events
            )
            # The Runs catalogue must not need to load the full link report.
            summary["noc_coverage"] = {
                "dispatches": len(traffic),
                "timed": sum(bool(row["ticks"]) for row in traffic),
                "transfers": sum(row["transfers"] for row in traffic),
            }
    pools = allocations(run / "traces/allocations.csv", cfg.get("mock_meshes", []))
    cfg["benchmark"] = measurements(run, cfg, events, traffic or [], pools, tensor_sizes)
    fallbacks = run / "traces/fallbacks.json"
    packing = run / "traces/input_packing.json"
    if packing.is_file():
        cfg["input_packing"] = load(packing)
    cfg["fallbacks"] = load(fallbacks) if fallbacks.is_file() else None
    cfg.update(summary)
    if cfg["backend"] == "ttsim":
        observed = evidence(run, cfg, events, ir)
        cfg["effective_settings"] = [
            {k: v for k, v in row.items() if k != "event_ids"} for row in observed["settings"]
        ]
        save(out / "optimisations.json", observed)
    if publishing:
        record_peak(cfg, "report", peak_rss())
    (out / "summary.md").write_text(capture_summary(cfg, traffic))
    save(run / "manifest.json", cfg)
    return summary


if __name__ == "__main__":
    import sys

    with suite_lock(Path(sys.argv[1])) as run:
        report(run)
