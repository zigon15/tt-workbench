"""Expand ordinary suite profiles and select a reproducible stock reference."""

from tt_trace.artifacts import load, model_path, profile_key, saved_profile, suite_profile
from tt_trace.benchmarks import compare_metric, metric

from .config import DEFAULT_WORKERS, TOLERANCES
from .optimizations import MAXIMUM_PERFORMANCE, OPTIONS

STOCK = {
    "control": {"conv_multiply_fusion": False, "d2m_fusion": False},
    "native": {"d2m_fusion": False},
    "d2m": {"conv_multiply_fusion": False},
    "maximum": {},
}


# D2M remains in the compatibility sweep. These trials exercise stock options
# that can run on the pinned simulator without changing precision or inputs.
BASELINE = {
    "control": {"conv_multiply_fusion": False},
    "native": {},
    "native-o1": {"optimization_level": 1},
    "no-fx": {"fx_fusion": False},
    "no-composites": {"composite_ops": False},
    "device-constants": {"const_eval_cpu": False},
    "no-permute": {"permute_matmul_fusion": False},
    "dram-saving": {"dram_saving": True},
}

SWEEPS = (
    "stock",
    "baseline",
    "tuning",
    "combined",
    "convolution",
    "precision",
    "input",
    "executor",
)


def stock_settings(trials, label):
    if trials is STOCK:
        return {**MAXIMUM_PERFORMANCE, **trials[label]}
    return {**MAXIMUM_PERFORMANCE, "d2m_fusion": False, "dram_saving": False, **trials[label]}


def combined_trials():
    return {
        "control": {},
        "rows": {"row_major_layouts": True},
        "dram": {"dram_saving": True},
        "device-constants": {"const_eval_cpu": False},
        **{f"l1-{v}": {"l1_usage_percent": v} for v in (75, 80, 90, 98)},
        **{f"layouts-{v}": {"max_legal_layouts": v} for v in (32, 128, 256)},
    }


def convolution_trials():
    return {
        "control": {},
        "full-buffers": {"conv_full_inner": True},
        "no-halo-move": {"conv_halo_reallocation": False},
        "block-32": {"conv_block_height": 32},
        "block-64": {"conv_block_height": 64},
        "split-reader": {"conv_split_reader": True},
        "single-reader": {"conv_split_reader": False},
        "prefer-block": {"conv_shards": "block"},
        "prefer-height": {"conv_shards": "height"},
        "beam-16": {"optimizer_beam": 16},
        "auto-grid": {"conv_shards": "auto-grid"},
        "auto-wide": {"conv_shards": "auto-grid", "optimizer_beam": 16, "max_legal_layouts": 128},
    }


def expand_sweeps(data, modes):
    """Share one build and queue, expanding each sweep from the original preset."""
    if len(modes) == 1:
        return expand_sweep(data, modes[0])
    if len(set(modes)) != len(modes):
        raise ValueError("Choose each compiler sweep only once")
    rows = []
    for mode in modes:
        for row in expand_sweep(data, mode)["profiles"]:
            # Preserve the final trial label (in particular, control) and
            # distinguish identical labels belonging to different searches.
            base, _, trial = row["variant"].rpartition("--")
            rows.append({**row, "variant": f"{base}--{mode}--{trial}"})
    return {**data, "profiles": rows}


def expand_sweep(data, mode):
    """Materialize each trial as a normal variant, preserving its exact preset for reruns."""
    patches = data.get("performance_patches", [])
    if mode not in SWEEPS:
        raise ValueError("Unknown compiler sweep")
    if mode in ("stock", "baseline") and patches:
        raise ValueError("A stock sweep requires --no-patches")
    if mode in ("tuning", "combined", "convolution") and "compiler-controls" not in patches:
        raise ValueError("A tuning sweep requires --patch compiler-controls")
    if mode == "convolution" and "phase4-controls" not in patches:
        raise ValueError("Convolution search requires --patch phase4-controls")
    rows = []
    for p in data["profiles"]:
        if p.get("backend") != "ttsim" or p.get("backward") != "none":
            raise ValueError("Compiler sweeps require TT-Sim inference (--forward-only)")
        if "noc" not in p and "device_timing" not in p:
            p = {"warmup": 1, "steps": 1, **p, "device_timing": True, "noc": False}
        if p.get("precision", "bfloat16") != "bfloat16" or not p.get("device_timing", p.get("noc")):
            raise ValueError("Compiler sweeps require BF16 and device timing")
        if any(p.get(k, v) != v for k, v in TOLERANCES["bfloat16"].items()):
            raise ValueError("Compiler sweeps require the default BF16 tolerances")
        if any(p.get(k) for k in ("compiler_perf_metrics", "optimizer_decision_trace")):
            raise ValueError("Collect diagnostics in a separate suite after timing")
        if mode in ("stock", "baseline"):
            if p.get("nhwc_input"):
                raise ValueError("Use the separate input sweep for host-packed images")
            settings = STOCK if mode == "stock" else BASELINE
            trials = {label: stock_settings(settings, label) for label in settings}
        elif mode == "precision":
            trials = {
                f: {"math_fidelity": f, "fp32_acc": True} for f in ("hifi4", "hifi3", "hifi2")
            }
        elif mode == "input":
            trials = {"nchw": {"nhwc_input": False}, "nhwc": {"nhwc_input": True}}
        elif mode == "executor":
            trials = {v: {"tt_mode": v} for v in ("metadata", "default")}
        elif mode in ("combined", "convolution"):
            if p.get("optimization_level") != 2:
                raise ValueError("Combined tuning requires optimization level 2")
            p = {**p, "conv_tuning": "both-buffers", "eltwise_activation_fusion": True}
            trials = combined_trials() if mode == "combined" else convolution_trials()
        else:
            if p.get("optimization_level") != 2:
                raise ValueError("Tuning requires an optimization level 2 reference")
            trials = {
                "control": {},
                "activation": {"eltwise_activation_fusion": True},
                "rows": {"row_major_layouts": True},
                "layouts": {"max_legal_layouts": 128},
                "l1": {"l1_usage_percent": 85},
                "act-buffer": {"conv_tuning": "act-buffer"},
                "weights-buffer": {"conv_tuning": "weights-buffer"},
                "both-buffers": {"conv_tuning": "both-buffers"},
                "full-inner": {"conv_tuning": "full-inner"},
                "reuse": {"conv_tuning": "reuse"},
            }
        for label, changes in trials.items():
            name = f"{p.get('variant', 'default')}--{label}"
            rows.append({**p, **changes, "variant": name})
    return {**data, "profiles": rows}


def confirmation(folder):
    """Build a normal suite from the fastest comparable screens, retaining controls."""
    state = load(folder / "suite.json")
    config = suite_profile(folder)
    if (
        state["status"] not in ("completed", "mismatch", "failed")
        or state.get("source_changed")
        or state.get("mixed_revisions")
    ):
        raise ValueError("Choose an inactive screen with stable sources")
    groups = {}
    build = state.get("provenance", {}).get("build_id")
    for row in config["profiles"]:
        if (
            row.get("backend") != "ttsim"
            or row.get("backward") != "none"
            or not row.get("device_timing")
            or row.get("noc")
        ):
            raise ValueError("Confirmation requires a TT-Sim inference screen without NoC")
        # A combined screen must give each sweep its own shortlist and control.
        parts = row.get("variant", "").rsplit("--", 2)
        sweep = parts[1] if len(parts) == 3 and parts[1] in SWEEPS else None
        group = tuple(
            row.get(k)
            for k in (
                "experiment",
                "size",
                "seed",
                "reference",
                "precision",
                "math_fidelity",
                "fp32_acc",
                "tt_mode",
                "nhwc_input",
            )
        ) + (sweep,)
        trials = groups.setdefault(group, [])
        key = profile_key(row)
        job = state["models"][key]
        if job["status"] != "passed":
            continue
        meta = load(model_path(folder, key, job) / "manifest.json")
        info = meta.get("provenance", {})
        stats = metric(meta, "step", "span_cycles")
        if (
            not build
            or info.get("build_id") != build
            or info.get("performance_patches") != state["provenance"].get("performance_patches")
            or meta.get("fallbacks") != []
            or not meta.get("model_sha256")
            or meta.get("tolerances") != TOLERANCES.get(meta.get("precision"))
            or row.get("compiler_perf_metrics")
            or row.get("optimizer_decision_trace")
            or not stats.get("steps")
            or stats["steps"] != meta.get("measured_steps")
            or stats.get("covered") != stats["steps"]
        ):
            continue
        original = saved_profile(meta)
        if "profiles" in original:
            original = original["profiles"][0]
        if original != row:
            raise ValueError(f"Saved settings differ from the measured capture: {key}")
        diff = compare_metric(trials[0][2] if trials else meta, meta, "step", "span_cycles", 5)
        if diff["warnings"] or not diff["candidate"]:
            continue
        trials.append((diff["candidate"], row, meta))
    selections = []
    for group, trials in groups.items():
        if not trials:
            raise ValueError(f"No passing, fully timed screen for {group[0]} (size {group[1]})")
        for rank, (_, row, _) in enumerate(sorted(trials, key=lambda item: item[0])):
            if rank < 3 or row.get("variant", "").split("--")[-1] == "control":
                selections.append({**row, "warmup": 1, "steps": 3, "noc": True})
    return {
        **{k: config[k] for k in ("performance_patches", "patch_snapshot") if k in config},
        "version": 1,
        "name": f"Confirm · {folder.name}",
        "workers": DEFAULT_WORKERS,
        "profiles": selections,
    }


def stock_reference(folder):
    """Choose the lowest median device span per group. Never rank incomplete work."""
    state = load(folder / "suite.json")
    config = suite_profile(folder)
    if (
        state["status"] in ("queued", "running", "cancelled")
        or state.get("source_changed")
        or state.get("mixed_revisions")
        or config.get("performance_patches")
        or state.get("provenance", {}).get("performance_patches")
    ):
        raise ValueError("Choose an inactive, stable, unpatched stock sweep")
    groups = {}
    for row in config["profiles"]:
        prefix, _, label = row.get("variant", "").rpartition("--")
        if not prefix or label not in (STOCK.keys() | BASELINE.keys()):
            raise ValueError("Expected profiles from --compiler-sweep stock or baseline")
        key = (row["experiment"], prefix)
        groups.setdefault(key, {})[label] = row
    selections = []
    for (_, prefix), trials in groups.items():
        settings = BASELINE if trials.keys() == BASELINE.keys() else STOCK
        if trials.keys() != settings.keys():
            raise ValueError(f"Incomplete stock sweep for {prefix}")
        reference = trials["control"]
        eligible = []
        first = None
        for label, row in trials.items():
            expected = {
                **reference,
                **stock_settings(settings, label),
                "variant": row["variant"],
            }
            if (
                row != expected
                or any(
                    row.get(k)
                    for k in ("nhwc_input", "compiler_perf_metrics", "optimizer_decision_trace")
                )
                or any(OPTIONS[k].requires_patch for k in row.keys() & OPTIONS.keys())
            ):
                raise ValueError("Unexpected configuration differences in stock sweep")
            key = profile_key(row)
            job = state["models"][key]
            if job["status"] != "passed":
                continue
            meta = load(model_path(folder, key, job) / "manifest.json")
            info = meta.get("provenance", {})
            if (
                meta.get("fallbacks") != []
                or meta.get("backend") != "ttsim"
                or info.get("performance_patches")
                or not info.get("build_id")
                or meta.get("tolerances") != TOLERANCES["bfloat16"]
                or meta.get("precision") != "bfloat16"
                or meta.get("backward") != "none"
                or meta.get("optimizations") != {k: row[k] for k in row.keys() & OPTIONS.keys()}
            ):
                continue
            if first and first["provenance"]["build_id"] != info["build_id"]:
                raise ValueError("Stock builds differ")
            comparison = compare_metric(first or meta, meta, "forward", "span_cycles", 5)
            if comparison["warnings"] or not comparison["candidate"]:
                continue
            first = first or meta
            eligible.append((comparison["candidate"], label, row))
        if not eligible:
            raise ValueError(f"No passing, fully timed variant for {prefix}")
        # Ties keep the earlier (less specialized) trial.
        _, _, winner = min(eligible, key=lambda item: item[0])
        selections.append({**winner, "variant": prefix})
    return {
        "version": 1,
        "name": f"Best stock · {folder.name}",
        "workers": 1,
        "profiles": selections,
    }
