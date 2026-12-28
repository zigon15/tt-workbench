"""Evidence from saved dispatch attributes, kernel metadata and compiler IR."""

import re
from collections import Counter, defaultdict
from pathlib import Path

from .artifacts import load, step_counts


def boolean(value):
    return {"true": True, "false": False, "1": True, "0": False}.get(str(value).lower())


def sdpa_issue(meta):
    """An explicit SDPA request needs evidence for every measured dispatch."""
    settings = meta.get("effective_settings") or []
    patches = meta.get("provenance", {}).get("performance_patches") or {}
    if (
        "attention-permute" in patches.get("sets", [])
        or "sdpa_precision" in meta.get("optimizations", {})
    ) and not {"sdpa_math_fidelity", "sdpa_fp32_acc"}.issubset(row["setting"] for row in settings):
        return "missing SDPA precision evidence"
    for row in settings:
        if row["setting"] not in ("sdpa_math_fidelity", "sdpa_fp32_acc"):
            continue
        if row["requested"] is not None and row["total"] and row["status"] != "applied":
            return "SDPA precision mismatch or incomplete evidence"
    return None


def field(text, key):
    match = re.search(r"\b" + key + r"=([\w:.-]+)", str(text))
    return match[1] if match else None


def dispatch(event):
    attr = event.get("attributes") or {}
    compute = attr.get("compute_kernel_config")
    kernels = (event.get("kernel_info") or {}).get("compute_kernels") or []
    fidelities = {str(k["math_fidelity"]).lower() for k in kernels if k.get("math_fidelity")}
    fidelity = field(compute, "math_fidelity")
    if fidelities:
        fidelity = ",".join(sorted(fidelities))
    layout = field(attr.get("memory_config", attr.get("output_mem_config")), "memory_layout")
    tiles = field(attr.get("block_config"), "act_block_h_ntiles")
    inputs = event.get("input_tensors") or []
    return {
        "event_id": event["id"],
        "step": event["step"],
        "phase": event["phase"],
        "operation": event["operation"],
        "device": event.get("device"),
        "dispatch_id": event.get("dispatch_id"),
        "math_fidelity": fidelity.lower() if fidelity else None,
        "fp32_acc": boolean(field(compute, "fp32_dest_acc_en")),
        "conv_shards": layout.split("::")[-1].lower().removesuffix("_sharded") if layout else None,
        "conv_block_height": int(tiles) * 32 if tiles and tiles.isdigit() else None,
        "activation": attr.get("activation"),
        "post_activations": attr.get("post_activations"),
        "binary_op": attr.get("binary_op_type"),
        "weight_dtype": inputs[1].get("dtype") if len(inputs) > 1 else None,
        "block": attr.get("block_config"),
        "grid": attr.get("parallelization_config"),
        "kernels": [k.get("source") or k.get("name") for k in kernels],
        **{
            key: boolean(attr.get(key))
            for key in (
                "enable_act_double_buffer",
                "enable_weights_double_buffer",
                "enable_activation_reuse",
                "fp32_partials",
                "full_inner_dim",
                "config_tensors_in_dram",
                "has_bias",
                "force_split_reader",
            )
        },
    }


def evidence(path, meta, events, ir, indices=None):
    """Scope dispatch evidence to selected measured calls; IR is whole-graph context."""
    start = step_counts(meta)[0]
    opts = meta.get("optimizations", {})
    selected = range(len(events)) if indices is None else indices
    calls = [
        dispatch(events[i])
        for i in selected
        if events[i]["step"] >= start
        and events[i]["operation"]
        in (
            "Conv2dDeviceOperation",
            "BinaryNgDeviceOperation",
            "MatmulDeviceOperation",
            "SDPAOperation",
        )
    ]
    conv = [c for c in calls if c["operation"] == "Conv2dDeviceOperation"]
    adds = [c for c in calls if str(c["binary_op"]).endswith("::ADD")]
    matrices = [c for c in calls if c["operation"] == "MatmulDeviceOperation"]
    attention = [c for c in calls if c["operation"] == "SDPAOperation"]
    records = defaultdict(list)
    for row in ir:
        file = Path(row.get("file", "")).name
        if (
            file.startswith(("shlo_frontend_", "ttir_"))
            or file.startswith("ttnn_")
            and not file.startswith("ttnn_runtime_")
        ):
            records[row["operation"]].append(f"{row['file']}:{row['line']}")
    ir_counts = [
        {"operation": op, "count": len(refs), "locations": refs}
        for op, refs in sorted(records.items())
    ]
    settings = []

    def record(key, requested, values, source, ids, *, applicable=True):
        known = [v for v in values if v is not None]
        matches = sum(v == requested for v in known) if requested is not None else None
        if not applicable:
            status = "inapplicable"
        elif not known or requested is None or len(known) != len(values):
            status = "unknown"
        elif matches == len(values):
            status = "applied"
        elif matches:
            status = "partial"
        else:
            status = "inactive"
        settings.append(
            {
                "setting": key,
                "requested": requested,
                "status": status,
                "matched": matches,
                "known": len(known),
                "total": len(values),
                "observed": dict(Counter(str(v) for v in known)),
                "source": source,
                "event_ids": ids,
            }
        )

    def check(key, wanted, rows, attr, convert=lambda v: v):
        record(
            key,
            wanted,
            [convert(r[attr]) if r[attr] is not None else None for r in rows],
            f"dispatch · {attr}",
            [r["event_id"] for r in rows],
            applicable=bool(rows) or not events,
        )

    tuning = opts.get("conv_tuning")
    for key, modes in (
        ("enable_act_double_buffer", ("act-buffer", "both-buffers")),
        ("enable_weights_double_buffer", ("weights-buffer", "both-buffers")),
        ("enable_activation_reuse", ("reuse",)),
    ):
        check(key, True if tuning in modes else None, conv, key)
    check(
        "conv_full_inner",
        opts.get("conv_full_inner", True if tuning == "full-inner" else None),
        conv,
        "full_inner_dim",
    )
    check("conv_block_height", opts.get("conv_block_height"), conv, "conv_block_height")
    check("conv_split_reader", opts.get("conv_split_reader"), conv, "force_split_reader")
    check(
        "conv_shards",
        opts.get("conv_shards") if opts.get("conv_shards") != "auto-grid" else None,
        conv,
        "conv_shards",
    )
    check("config_tensors_in_dram", None, conv, "config_tensors_in_dram")
    check("conv_relu", None, conv, "activation", lambda v: "::RELU" in str(v))
    check(
        "eltwise_activation_fusion",
        opts.get("eltwise_activation_fusion"),
        adds,
        "post_activations",
        lambda v: "::RELU" in str(v),
    )
    fidelity = opts.get("math_fidelity") if opts.get("math_fidelity") != "ttnn_default" else None
    check("math_fidelity", fidelity, conv + matrices, "math_fidelity")
    check("fp32_acc", opts.get("fp32_acc"), conv + matrices, "fp32_acc")
    override = opts.get("sdpa_precision")
    check(
        "sdpa_math_fidelity",
        override.split("-")[0] if override else fidelity,
        attention,
        "math_fidelity",
    )
    check("sdpa_fp32_acc", False if override else opts.get("fp32_acc"), attention, "fp32_acc")
    check(
        "weight_dtype",
        opts.get("weight_dtype"),
        matrices,
        "weight_dtype",
        lambda v: {"BFLOAT8_B": "bfp_bf8", "BFLOAT4_B": "bfp_bf4"}.get(v, v),
    )

    # A missing BatchNorm by itself cannot prove fusion. Require matching input
    # and output counts and bias preparation in the final graph as well.
    bn = len(records.get("stablehlo.batch_norm_inference", []))
    bias = len(records.get("ttnn.prepare_conv2d_bias", []))
    left = len(records.get("ttnn.batch_norm_inference", []))
    lowered = len(records.get("ttnn.conv2d", []))
    folded = None
    if bn and lowered == bn and meta.get("backward") == "none":
        if bias == bn and not left and not any("BatchNorm" in e["operation"] for e in events):
            folded = True
        elif left == bn:
            folded = False
    record(
        "conv_multiply_fusion",
        opts.get("conv_multiply_fusion"),
        [folded] * bn,
        f"whole graph · {bn} BatchNorm inputs, {left} retained, {bias} prepared biases, {lowered} convolutions",
        [],
    )
    if "nhwc_input" in opts:
        layout = meta.get("input_packing", {}).get("layout")
        record(
            "nhwc_input",
            opts["nhwc_input"],
            [layout == "NHWC" if layout else None],
            "host packing",
            [],
        )
    for key in sorted(
        opts.keys() - {s["setting"] for s in settings} - {"conv_tuning", "sdpa_precision"}
    ):
        record(key, opts[key], [], "request only", [])
    settings.sort(key=lambda s: s["requested"] is None)
    file = path / "traces/compiler_options.json"
    resolved = load(file) if file.is_file() and file.resolve() == file.absolute() else {}
    return {
        "settings": settings,
        "dispatches": calls,
        "ir_counts": ir_counts,
        "resolved": [
            {"stage": stage, "key": key, "value": value}
            for stage, options in resolved.items()
            for key, value in options.items()
        ],
    }


def inspect_capture(path, *, step=None, phase=None, module=None):
    from .bottlenecks import analyse
    from .cycles import read_kernel_cycles
    from .noc import read_traffic, topology_for_run
    from .traces import lowering, separate_mock_dispatches

    report = path / "reports"
    ir = load(report / "lowering.json") if (report / "lowering.json").exists() else lowering(path)
    events = load(report / "events.json") if (report / "events.json").exists() else []
    meta = load(path / "manifest.json")
    links = load(report / "associations.json") if (report / "associations.json").exists() else []
    separate_mock_dispatches(path, meta, events, links)
    names = defaultdict(dict)
    for link in links:
        if link.get("module"):
            names[link["event_id"]][link["module"]] = None
    modules = [list(names[e["id"]]) for e in events]
    selected = [
        i
        for i, e in enumerate(events)
        if (step is None or e["step"] == step)
        and (phase is None or phase == e["phase"])
        and (module is None or module in modules[i] or e.get("attribution") == module)
    ]
    timing = read_kernel_cycles(path)
    spans = [timing.get((e.get("device"), e.get("dispatch_id"))) for e in events]
    traffic = read_traffic(path, topology_for_run(path)) if meta["backend"] == "ttsim" else {}
    return {
        **evidence(path, meta, events, ir, selected),
        **analyse(meta, events, spans, modules, traffic, selected),
    }
