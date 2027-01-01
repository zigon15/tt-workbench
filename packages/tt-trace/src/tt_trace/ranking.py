"""Offline eligibility, comparable workloads and reusable winning presets."""

import hashlib
import json
import math
from collections import defaultdict

from .artifacts import (
    load,
    model_path,
    profile_key,
    run_id,
    saved_profile,
    step_counts,
    suite_profile,
)
from .benchmarks import metric
from .effectiveness import evidence, sdpa_issue

TOLERANCES = {
    "float32": {"atol": 1e-5, "rtol": 1e-5, "relative_l2": 1e-5},
    "bfloat16": {"atol": 0.125, "rtol": 0.05, "relative_l2": 0.04},
}


def fingerprint(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode()).hexdigest()


def workload(meta):
    """Include instrumentation and base stack. Patch builds compete in separate rankings."""
    info = meta.get("provenance", {})
    opts = meta.get("optimizations", {})
    fields = (
        "experiment",
        "backend",
        "size",
        "batch_size",
        "input_shape",
        "backward",
        "seed",
        "fixture_sha256",
        "model_sha256",
        "precision",
        "reference_precision",
        "tt_mode",
        "profiler_program_support_count",
        "noc",
        "noc_firmware",
        "op_model",
        "simulator_sha256",
        "tracy_capture",
        "tolerances",
    )
    return {
        **{k: meta.get(k) for k in fields},
        # Preserve the fingerprint of pre-frontend leaderboards and pinned baselines.
        **(
            {"compiler_stack": "aligned"}
            if meta.get("stack") == "aligned" and meta.get("frontend", "xla") == "xla"
            else {}
        ),
        **(
            {"frontend": "crank", "execution": meta["execution"]}
            if meta.get("frontend") == "crank"
            else {}
        ),
        **({"probe_relu": meta["probe_relu"]} if meta.get("probe_relu") else {}),
        **({"probe_batchnorm": meta["probe_batchnorm"]} if meta.get("probe_batchnorm") else {}),
        "steps": step_counts(meta),
        "device_timing": meta.get("device_timing", bool(meta.get("noc"))),
        "workers": info.get("workers", 1),
        **({"shared_queue": True} if info.get("shared_queue") else {}),
        **({"async_reports": True} if info.get("async_reports") else {}),
        **(
            {"adaptive_workers": True, "ram_target": info.get("ram_target")}
            if info.get("adaptive_workers")
            else {}
        ),
        "stack": {
            k: {field: v.get(field) for field in ("commit", "patch_sha256", "untracked")}
            for k, v in info.get("repositories", {}).items()
            if k != "workbench"
        },
        **{k: opts.get(k) for k in ("math_fidelity", "fp32_acc", "weight_dtype")},
        **({"sdpa_precision": opts["sdpa_precision"]} if "sdpa_precision" in opts else {}),
        "nhwc_input": opts.get("nhwc_input", False),
        "aot_autograd": opts.get("aot_autograd", True),
        "lazy_execution": opts.get("lazy_execution", False),
    }


def capture_meta(path):
    """Recheck historical attention trials without rewriting pinned manifests."""
    meta = load(path / "manifest.json")
    sets = (meta.get("provenance", {}).get("performance_patches") or {}).get("sets", [])
    settings = meta.get("effective_settings") or []
    if "attention-permute" in sets and not any(s["setting"] == "sdpa_fp32_acc" for s in settings):
        file = path / "reports/events.json"
        if file.is_file() and file.resolve() == file.absolute():
            rows = evidence(path, meta, load(file), [])["settings"]
            meta["effective_settings"] = settings + [
                {k: v for k, v in row.items() if k != "event_ids"}
                for row in rows
                if row["setting"].startswith("sdpa_")
            ]
    return meta


def failures(meta):
    """Safety gates shared with retention, including for old measurement formats."""
    reasons = []
    if issue := sdpa_issue(meta):
        reasons.append(issue)
    if meta.get("backend") != "ttsim":
        reasons.append("requires TT-Sim")
    if meta.get("status") != "completed" or meta.get("cancelled"):
        reasons.append("incomplete execution")
    if meta.get("source_changed"):
        reasons.append("source changed")
    if meta.get("numeric_pass") is not True:
        reasons.append("numerical checks")
    if meta.get("fallbacks") != []:
        reasons.append("fallbacks or unknown fallback count")
    if not meta.get("fixture_sha256") or not meta.get("model_sha256"):
        reasons.append("missing fixture or model identity")
    if meta.get("backward") != "none" and meta.get("training_quality") != "pass":
        reasons.append("gradient quality")
    if meta.get("probe_relu"):
        reasons.append("ReLU diagnostics")
    if meta.get("probe_batchnorm"):
        reasons.append("BatchNorm diagnostics")
    if meta.get("jit_diagnostics") or any(
        meta.get("optimizations", {}).get(k)
        for k in ("compiler_perf_metrics", "optimizer_decision_trace")
    ):
        reasons.append("compiler diagnostics")
    return reasons


def exclusions(meta, suite=None, job=None):
    reasons = failures(meta)
    info = meta.get("provenance", {})
    if not info.get("build_id"):
        reasons.append("missing build identity")
    patches = info.get("performance_patches")
    if patches and (not patches.get("sets") or not patches.get("sha256")):
        reasons.append("missing patch identity")
    if suite:
        if suite.get("source_changed") or suite.get("mixed_revisions"):
            reasons.append("unstable suite sources")
        if suite.get("status") in ("running", "queued") or (job and job.get("status") != "passed"):
            reasons.append("active suite or unsuccessful capture")
        base = suite.get("provenance", {})
        if (
            base.get("build_id") != info.get("build_id")
            or base.get("performance_patches") != patches
        ):
            reasons.append("suite build or patches differ")
    if not meta.get("tolerances") or meta["tolerances"] != TOLERANCES.get(meta.get("precision")):
        reasons.append("nonstandard numerical limits")
    stats = metric(meta, "step", "span_cycles")
    value = stats.get("median")
    count = meta.get("measured_steps")
    samples = [s for s in meta.get("benchmark", {}).get("samples", []) if s["phase"] == "step"]
    if (
        not meta.get("device_timing", meta.get("noc"))
        or not count
        or stats.get("steps") != count
        or stats.get("covered") != count
        or type(value) not in (int, float)
        or not math.isfinite(value)
        or value <= 0
        or (
            samples
            and (
                len(samples) != count
                or any(
                    not s.get("calls")
                    or s.get("timed_calls") != s["calls"]
                    or not s.get("span_cycles")
                    for s in samples
                )
            )
        )
    ):
        reasons.append("missing or partial device timing")
    return reasons


def candidates(folder):
    """Yield the current attempts, retaining failures for inspection."""
    suite = load(folder / "suite.json") if (folder / "suite.json").is_file() else {}
    jobs = suite.get("models", {}) if suite else {folder.name: {}}
    for key, job in jobs.items():
        path = model_path(folder, key, job) if suite else folder
        if path.resolve() != path.absolute() or (path / "manifest.json").is_symlink():
            continue
        if (path / "manifest.json").is_file():
            meta = capture_meta(path)
        else:
            meta = {"experiment": job.get("experiment", key), **job}
        reasons = exclusions(meta, suite, job)
        if meta.get("run_id") != run_id(path) or (suite and profile_key(meta) != key):
            reasons.append("capture identity differs")
        yield path, meta, reasons


def matches(row, where):
    return all(
        k in row and type(row[k]) is type(v) and row[k] == v for k, v in (where or {}).items()
    )


def winners(folder, *, variant=None, selections=None, role="fastest", where=None):
    """Return one profile per comparable group; a named variant is an explicit selection."""
    config = suite_profile(folder)
    rows = {profile_key(p): p for p in config["profiles"]}
    groups = defaultdict(list)
    for path, meta, reasons in candidates(folder):
        if variant is not None and meta.get("variant") != variant:
            continue
        if reasons:
            continue
        row = rows[profile_key(meta)]
        if not matches(row, where):
            continue
        original = saved_profile(meta)
        if original.get("profiles", [original])[0] != row:
            raise ValueError(f"Saved settings differ: {path.name}")
        groups[fingerprint(workload(meta))].append(
            (metric(meta, "step", "span_cycles")["median"], row, run_id(path))
        )
    if not groups:
        raise ValueError("No eligible timed result for this selection")
    chosen = []
    for key, group in groups.items():
        if role != "fastest":
            pinned = (selections or {}).get(key, {}).get(role)
            group = [item for item in group if item[2] == pinned]
            if not group:
                raise ValueError(f"No eligible {role} pinned in this suite for group {key[:9]}")
        chosen.append(min(group, key=lambda item: item[0]))
    return {
        "version": 1,
        "workers": 1,
        "profiles": [row for _, row, _ in chosen],
        **{k: config[k] for k in ("performance_patches", "patch_snapshot") if k in config},
    }, [key for _, _, key in chosen]
