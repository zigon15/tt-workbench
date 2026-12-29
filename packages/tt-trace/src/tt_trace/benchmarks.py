"""Lightweight measured-step statistics shared by capture and offline history."""

import json
from statistics import median

from .artifacts import step_counts
from .cycles import read_kernel_cycles
from .effectiveness import sdpa_issue

XLA_MODES = {"default": "Performance (default)", "metadata": "Diagnostics (metadata)"}


def xla_mode_label(meta, *, unknown="Unrecorded"):
    """Read the recorded executor without applying today's defaults to old runs."""
    if meta.get("backend") != "ttsim" or meta.get("frontend", "xla") != "xla":
        return None
    mode = meta.get("tt_mode", meta.get("profile", {}).get("tt_mode"))
    return XLA_MODES.get(mode, mode or unknown)


def xla_mode_warning(before, after):
    left, right = xla_mode_label(before), xla_mode_label(after)
    if left and right and left != right:
        return f"TT-XLA execution modes differ: {left} → {right}. Dispatch counts can change."
    return None


METRICS = {
    "cycles": ("Dispatch cycles", "cycles"),
    "span_cycles": ("Device span", "cycles"),
    "host_ns": ("Synchronized host", "ns"),
    "calls": ("Calls", "calls"),
    "kernels": ("Kernel launches", "kernels"),
    "payload_bytes": ("NoC payload", "B"),
    "peak_live_bytes": ("Peak live", "B"),
    "core_pct": ("Core participation", "%"),
    "padding_pct": ("Padding overhead", "%"),
}


def host_times(run):
    times = {}
    path = run / "traces/phases.jsonl"
    if path.is_file():
        for line in path.read_text().splitlines():
            try:
                row = json.loads(line)
                times[row["step"], row["phase"]] = row["synchronised_host_ns"]
            except (KeyError, TypeError, ValueError):
                continue
    return times


def measurements(run, cfg, events, noc, pools, tensor_sizes):
    """Retain samples; a partial sum must never win a performance comparison."""
    times = host_times(run)
    cycles = read_kernel_cycles(run)
    traffic = {row["event_id"]: row for row in noc}
    passes = ["forward"] if cfg.get("backward") == "none" else ["forward", "backward"]
    samples = []
    warmup, _, total = step_counts(cfg)
    for step in range(warmup, total):
        for phase in ("step", *passes):
            phases = passes if phase == "step" else [phase]
            rows = [e for e in events if e["step"] == step and e["phase"] in phases]
            complete = all(any(e["phase"] == p for e in rows) for p in phases)
            spans = [cycles.get((e.get("device"), e.get("dispatch_id"))) for e in rows]
            spans = [s for s in spans if s and s.duration is not None]
            timed = complete and len(spans) == len(rows)
            groups = [traffic[e["id"]] for e in rows if e["id"] in traffic]
            active = [
                g for g in groups if g.get("active_cores") is not None and g.get("total_cores")
            ]
            sizes = [s for e in rows if (s := tensor_sizes(e))]
            logical = sum(s[0] for s in sizes)
            timestamps = [e["tracy_ns"] for e in rows if e.get("tracy_ns") is not None]
            kernels = [e["kernel_info"] for e in rows if e.get("kernel_info")]
            samples.append(
                {
                    "step": step,
                    "phase": phase,
                    "calls": len(rows) if complete else None,
                    "timed_calls": len(spans),
                    "traffic_calls": len(groups),
                    "core_calls": len(active),
                    "tensor_calls": len(sizes),
                    "cycles": sum(s.duration for s in spans) if timed else None,
                    "span_cycles": max(s.end for s in spans) - min(s.start for s in spans)
                    if timed and len({e["device"] for e in rows}) == 1
                    else None,
                    "host_ns": sum(times[step, p] for p in phases)
                    if all((step, p) in times for p in phases)
                    else None,
                    "kernels": sum(
                        len(k.get(key) or [])
                        for k in kernels
                        for key in ("compute_kernels", "datamovement_kernels")
                    )
                    if complete and len(kernels) == len(rows)
                    else None,
                    "payload_bytes": sum(n["bytes"] for g in groups for n in g["networks"])
                    if complete and len(groups) == len(rows)
                    else None,
                    "peak_live_bytes": max(
                        sum(pool.live(t) for pool in pools.values()) for t in timestamps
                    )
                    if pools and complete and len(timestamps) == len(rows)
                    else None,
                    "core_pct": 100
                    * sum(g["active_cores"] for g in active)
                    / sum(g["total_cores"] for g in active)
                    if active
                    else None,
                    "padding_pct": 100 * (sum(s[1] for s in sizes) - logical) / logical
                    if logical
                    else None,
                }
            )
    summary = {}
    for phase in ("step", *passes):
        selected = [s for s in samples if s["phase"] == phase]
        summary[phase] = {}
        for key in METRICS:
            series = [s[key] for s in selected if s[key] is not None]
            summary[phase][key] = {
                "median": median(series) if series and len(series) == len(selected) else None,
                "min": min(series, default=None),
                "max": max(series, default=None),
                "covered": len(series),
                "steps": len(selected),
            }
    return {"samples": samples, "summary": summary}


def metric(meta, phase, key):
    return meta.get("benchmark", {}).get("summary", {}).get(phase, {}).get(key, {})


def compare_metric(before, after, phase, key, threshold):
    """Match work while allowing the compiler and source revisions to change."""
    a = metric(before, phase, key).get("median")
    b = metric(after, phase, key).get("median")
    reasons = []
    if sdpa_issue(before) or sdpa_issue(after):
        reasons.append("unverified SDPA precision")
    if before.get("optimizations", {}).get("sdpa_precision") != after.get("optimizations", {}).get(
        "sdpa_precision"
    ):
        reasons.append("sdpa_precision")
    first, second = (m.get("provenance", {}) for m in (before, after))
    if first.get("async_reports", False) != second.get("async_reports", False):
        reasons.append("asynchronous reporting")
    if (first.get("shared_queue") or second.get("shared_queue")) and any(
        first.get(k) != second.get(k) for k in ("shared_queue", "workers")
    ):
        reasons.append("shared queue scheduling")
    if before.get("probe_relu") or after.get("probe_relu"):
        reasons.append("ReLU diagnostics")
    if before.get("probe_batchnorm") or after.get("probe_batchnorm"):
        reasons.append("BatchNorm diagnostics")
    if (first.get("adaptive_workers") or second.get("adaptive_workers")) and any(
        first.get(k) != second.get(k) for k in ("adaptive_workers", "ram_target", "workers")
    ):
        reasons.append("adaptive scheduling")
    if before.get("backend") == after.get("backend") == "ttsim" and (
        before.get("frontend", "xla") != after.get("frontend", "xla")
    ):
        reasons.append("frontend")
    if before.get("execution", "compiled") != after.get("execution", "compiled"):
        reasons.append("execution")
    if warning := xla_mode_warning(before, after):
        reasons.append(warning)
    elif before.get("tt_mode") != after.get("tt_mode"):
        reasons.append("tt_mode")
    if before.get("backend") == after.get("backend") == "ttsim":

        def stack(meta):
            return meta.get("stack", "aligned" if meta.get("frontend") == "crank" else "reference")

        if stack(before) != stack(after):
            reasons.append("compiler stack")
    if step_counts(before) != step_counts(after):
        reasons.append("step counts")
    if before.get("device_timing", bool(before.get("noc"))) != after.get(
        "device_timing", bool(after.get("noc"))
    ):
        reasons.append("device timing")
    for field in (
        "experiment",
        "backend",
        "fixture_sha256",
        "model_sha256",
        "precision",
        "backward",
        "batch_size",
        "size",
        "noc",
        "profiler_program_support_count",
        "noc_firmware",
        "op_model",
        "tolerances",
        "simulator_sha256",
        "tracy_capture",
    ):
        if before.get(field) != after.get(field):
            reasons.append(field)
    if any(
        m.get("status") != "completed"
        or m.get("numeric_pass") is not True
        or m.get("source_changed")
        or not m.get("fixture_sha256")
        for m in (before, after)
    ):
        reasons.append("execution, source or checks")
    if key == "host_ns" and any(
        m.get("provenance", {}).get("workers", 1) > 1 for m in (before, after)
    ):
        reasons.append("concurrent host timing")
    if a is None or b is None:
        reasons.append("missing measurement")
    delta = None if reasons else b - a
    change = None if delta is None or not a else 100 * delta / a
    return {
        "baseline": a,
        "candidate": b,
        "delta": delta,
        "change_pct": change,
        "regression": change > threshold if change is not None and key != "core_pct" else None,
        "warnings": reasons,
    }
