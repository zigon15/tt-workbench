"""Measured dispatch costs and disjoint, per-device interval accounting."""

from collections import Counter, defaultdict

from .artifacts import step_counts
from .effectiveness import dispatch, evidence

KINDS = {
    "convolution": ("conv2d", "convolution"),
    "matrix": ("matmul", "linear"),
    "elementwise": ("binary", "unary", "eltwise", "elementwise"),
    "layout": (
        "permute",
        "tilize",
        "untilize",
        "transpose",
        "reshard",
        "interleavedto",
        "shardedto",
        "reshape",
    ),
    "halo": ("halo",),
    "movement": ("move", "copy", "transfer", "readbuffer", "writebuffer"),
}


def category(operation):
    name = operation.lower()
    return next((key for key, patterns in KINDS.items() if name.startswith(patterns)), "other")


def breakdown(intervals):
    """Account for hidden calls before classifying gaps. Count overlapping time once."""
    counts = {key + "_cycles": 0 for key in (*KINDS, "other", "gap", "overlap", "hidden", "span")}
    changes = defaultdict(Counter)
    for span, kind in intervals:
        if not span or span.end is None or span.end < span.start:
            return dict.fromkeys(counts)
        changes[span.start][kind] += 1
        changes[span.end][kind] -= 1
    active = Counter()
    previous = None
    for tick, delta in sorted(changes.items()):
        if previous is not None:
            visible = active.total() - active["hidden"]
            if visible > 1:
                key = "overlap"
            elif visible:
                key = next(k for k, v in active.items() if k != "hidden" and v)
            else:
                key = "hidden" if active["hidden"] else "gap"
            counts[f"{key}_cycles"] += tick - previous
            counts["span_cycles"] += tick - previous
        active.update(delta)
        previous = tick
    return counts


def summary(group, rows):
    times = [r["cycles"] for r in rows if r["cycles"] is not None]
    traffic = [r["payload_bytes"] for r in rows if r["payload_bytes"] is not None]
    known = len(times) == len(rows)
    return {
        **group,
        "cycles": sum(times) if known else None,
        "calls": len(rows),
        "timed": len(times),
        "payload_bytes": sum(traffic) if len(traffic) == len(rows) else None,
        "kernels": sum(r["kernels"] for r in rows)
        if all(r["kernels"] is not None for r in rows)
        else None,
        "layout_calls": sum(r["category"] == "layout" for r in rows),
        "reshards": sum("reshard" in r["operation"].lower() for r in rows),
        "compute_cycles": sum(
            r["cycles"] for r in rows if r["category"] in ("matrix", "convolution", "elementwise")
        )
        if known
        else None,
        "data_movement_cycles": sum(
            r["cycles"] for r in rows if r["category"] in ("layout", "movement", "halo")
        )
        if known
        else None,
        "configurations": list(
            dict.fromkeys(r["configuration"] for r in rows if r["configuration"])
        ),
        "event_ids": [
            r["event_id"] for r in sorted(rows, key=lambda r: r["cycles"] or 0, reverse=True)
        ],
    }


def analyse(meta, events, spans, modules, traffic, indices=None):
    start = step_counts(meta)[0]
    visible = set(range(len(events)) if indices is None else indices)
    groups = defaultdict(list)
    layers = defaultdict(list)
    intervals = defaultdict(list)
    selected = set()
    for i, event in enumerate(events):
        if event["step"] < start:
            continue
        kind = category(event["operation"])
        key = (event["step"], event.get("device"))
        span = spans[i]
        intervals[key].append((span, kind if i in visible else "hidden"))
        if i not in visible:
            continue
        selected.add(key)
        layer = " + ".join(modules[i]) or event.get("attribution", "unresolved")
        kernels = event.get("kernel_info")
        payload = traffic.get((key[1], event.get("dispatch_id")))
        config = ""
        if (
            kind in ("convolution", "matrix", "elementwise")
            or event["operation"] == "SDPAOperation"
        ):
            cfg = dispatch(event)
            config = ", ".join(
                f"{k}={cfg[k]}"
                for k in (
                    "conv_shards",
                    "conv_block_height",
                    "enable_act_double_buffer",
                    "enable_weights_double_buffer",
                    "enable_activation_reuse",
                    "activation",
                    "post_activations",
                    "math_fidelity",
                    "fp32_acc",
                )
                if cfg[k] is not None
            )
        row = {
            "event_id": event["id"],
            "cycles": span.duration if span else None,
            "category": kind,
            "operation": event["operation"],
            "configuration": config,
            "payload_bytes": sum(t.size for t in payload.transfers) if payload else None,
            "kernels": sum(
                len(kernels.get(k) or []) for k in ("compute_kernels", "datamovement_kernels")
            )
            if kernels
            else None,
        }
        groups[layer, event["phase"], event["operation"]].append(row)
        layers[layer, event["phase"]].append(row)
    steps = []
    for (step, device), calls in intervals.items():
        if (step, device) in selected:
            steps.append(
                {
                    "step": step,
                    "device": device,
                    "calls": len(calls),
                    "timed": sum(bool(span and span.duration is not None) for span, _ in calls),
                    **breakdown(calls),
                }
            )

    def ranked(data, keys):
        rows = [summary(dict(zip(keys, k, strict=True)), v) for k, v in data.items()]
        return sorted(
            rows, key=lambda r: r["cycles"] if r["cycles"] is not None else -1, reverse=True
        )

    return {
        "spans": steps,
        "bottlenecks": ranked(groups, ("layer", "phase", "operation")),
        "layer_costs": ranked(layers, ("layer", "phase")),
    }


def run_analysis(run, indices):
    return {
        **evidence(run.path, run.meta, run.events, run.ir, indices),
        **analyse(run.meta, run.events, run.cycles, run.modules, run.traffic, indices),
    }


def differences(before, after):
    rows = []

    def index(report):
        return {(r["layer"], r["phase"]): r for r in report["layer_costs"]}

    a, b = index(before), index(after)
    for layer, phase in sorted(a.keys() | b.keys()):
        left = a.get((layer, phase), {})
        right = b.get((layer, phase), {})
        result = {"layer": layer, "phase": phase}
        for field in (
            "cycles",
            "calls",
            "kernels",
            "compute_cycles",
            "data_movement_cycles",
            "layout_calls",
            "reshards",
            "payload_bytes",
        ):
            x, y = left.get(field), right.get(field)
            result.update(
                {
                    f"before_{field}": x,
                    f"after_{field}": y,
                    f"delta_{field}": y - x if x is not None and y is not None else None,
                }
            )
        result.update(
            before_settings=left.get("configurations"), after_settings=right.get("configurations")
        )
        rows.append(result)
    rows.sort(key=lambda r: (r["delta_cycles"] is not None, r["delta_cycles"] or 0), reverse=True)
    ir_a, ir_b = (
        {r["operation"]: r["count"] for r in report["ir_counts"]} for report in (before, after)
    )
    changes = (
        [
            {"operation": op, "before": ir_a.get(op, 0), "after": ir_b.get(op, 0)}
            for op in sorted(ir_a.keys() | ir_b.keys())
            if ir_a.get(op) != ir_b.get(op)
        ]
        if ir_a and ir_b
        else []
    )
    return {"layer_changes": rows, "ir_changes": changes}
