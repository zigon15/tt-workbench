"""Compare two captures using the same call filters and accounting as Performance."""

from tt_trace.artifacts import run_id, step_counts

from .archive import archive_writer, encode, write_csv
from .metrics import METRICS
from .statistics import aggregate

PEAKS = {
    "pressure_pct": ("Peak link pressure", "%", "links"),
    "shared_flows": ("Peak shared flows", "flows", "links"),
    "distance_hops": ("Longest endpoint route", "hops", "pairs"),
    "byte_hops": ("Peak endpoint transport cost", "B·hops", "pairs"),
    "dram_bytes": ("Peak DRAM tile traffic", "B", "tiles"),
    "l1_bytes": ("Peak core L1", "B", "tiles"),
}


def measure(run, filters):
    indices = run.matching(**filters)
    totals = run.stats.totals(indices)
    groups = {}
    for i in indices:
        row = run.stats.rows[i]
        key = row["layer"], row["phase"], row["operation"]
        groups.setdefault(key, []).append(row)
    samples = {k: (totals[k], totals[spec.coverage]) for k, spec in METRICS.items()}
    if not run.cpu and hasattr(run.stats, "chip_metrics"):
        peaks = [run.stats.chip_metrics(i).maxima() for i in indices]
        for key, (_, _, domain) in PEAKS.items():
            values = [p[domain, key] for p in peaks if (domain, key) in p]
            samples[key] = max(values, default=None), len(values)
    return samples, {k: aggregate(rows) for k, rows in groups.items()}


def settings(run):
    meta = run.meta
    values = {
        k: meta.get(k)
        for k in (
            "experiment",
            "backend",
            "size",
            "seed",
            "fixture_sha256",
            "precision",
            "backward",
            "tt_mode",
            "reference",
            "noc",
            "profiler_program_support_count",
            "simulator_sha256",
            "tracy_capture",
            "model_source",
            "model_sha256",
            "source_changed",
            "op_model",
            "noc_firmware",
        )
    }
    values["batch_size"] = meta.get("batch_size", 1)
    values.update(meta.get("tolerances", {}))
    values.update(meta.get("optimizations", {"fp32_acc": True} if meta.get("fp32_acc") else {}))
    values["warmup_steps"], values["measured_steps"], values["total_steps"] = step_counts(meta)
    values["timeout"] = meta.get("timeout", meta.get("profile", {}).get("timeout"))
    values.update({f"runtime.{k}": v for k, v in meta.get("versions", {}).items()})
    provenance = meta.get("provenance", {})
    for key in ("runtime", "workers", "build_id", "dirty"):
        values[f"runtime.{key}"] = provenance.get(key)
    for repo, info in provenance.get("repositories", {}).items():
        for key in ("commit", "dirty", "patch_sha256", "untracked"):
            values[f"source.{repo}.{key}"] = info.get(key)
    values.pop("version", None)
    return values


def difference(key, a, b, counts, group=None):
    if key in METRICS:
        label, unit = METRICS[key].label, METRICS[key].unit
    else:
        label, unit, _ = PEAKS[key]
    before, after = a[0], b[0]
    delta = after - before if before is not None and after is not None else None
    layer, phase, operation = group or ("", "", "")
    return {
        "layer": layer,
        "phase": phase,
        "operation": operation,
        "metric": key,
        "label": label,
        "unit": unit,
        "baseline": before,
        "candidate": after,
        "delta": delta,
        "delta_unit": "pp" if unit == "%" else unit,
        "baseline_covered": a[1],
        "baseline_calls": counts[0],
        "candidate_covered": b[1],
        "candidate_calls": counts[1],
    }


def compare_runs(baseline, candidate, filters):
    left, right = settings(baseline), settings(candidate)
    changes = [
        {"setting": key, "baseline": left.get(key), "candidate": right.get(key)}
        for key in sorted(left.keys() | right.keys())
        if left.get(key) != right.get(key)
    ]
    sensitive = {
        "experiment",
        "backend",
        "fixture_sha256",
        "measured_steps",
        "warmup_steps",
        "model_sha256",
        "size",
        "batch_size",
        "precision",
        "noc",
        "backward",
        "profiler_program_support_count",
        "noc_firmware",
        "simulator_sha256",
        "tt_mode",
        "tracy_capture",
    }
    warnings = []
    changed = [
        c["setting"]
        for c in changes
        if c["setting"] in sensitive or c["setting"].startswith(("runtime.", "source."))
    ]
    if changed:
        warnings.append(f"Check differences in {', '.join(changed)}.")
    if not left.get("fixture_sha256") or not right.get("fixture_sha256"):
        warnings.append("Fixture identity unavailable.")
    a, groups_a = measure(baseline, filters)
    b, groups_b = measure(candidate, filters)
    counts = a["calls"][0], b["calls"][0]
    runs = []
    for name, run, count in zip(("Baseline", "Candidate"), (baseline, candidate), counts):
        passed = run.meta.get("numeric_pass")
        if run.meta.get("source_changed"):
            warnings.append(f"{name}: source changed during capture.")
        if run.meta["status"] != "completed" or passed is not True:
            warnings.append(f"{name}: execution or numerical checks failed or unavailable.")
        if not count:
            warnings.append(f"{name}: no matching calls.")
        runs.append(
            {
                "run_id": run_id(run.path),
                "numeric_pass": passed,
                "status": run.meta["status"],
                "run_calls": len(run.events),
                "calls": count,
                "settings": settings(run),
            }
        )
    rows = [
        difference(key, a.get(key, (None, 0)), b.get(key, (None, 0)), counts)
        for key in (*METRICS, *PEAKS)
        if key in a or key in b
    ]
    groups = []
    for key in sorted(groups_a.keys() | groups_b.keys()):
        ga, gb = groups_a.get(key, {}), groups_b.get(key, {})
        for metric, spec in METRICS.items():
            coverage = spec.coverage
            if ga.get(metric) is None and gb.get(metric) is None:
                continue
            groups.append(
                difference(
                    metric,
                    (ga.get(metric), ga.get(coverage, 0)),
                    (gb.get(metric), gb.get(coverage, 0)),
                    (ga.get("calls", 0), gb.get("calls", 0)),
                    key,
                )
            )
    return {
        "version": 1,
        "baseline": runs[0],
        "candidate": runs[1],
        "filters": filters,
        "link_capacity_bpt": getattr(candidate, "link_capacity", None),
        "warnings": warnings,
        "settings": changes,
        "metrics": rows,
        "groups": groups,
    }


def export_comparison(report, destination):
    with archive_writer(destination) as archive:
        archive.writestr("comparison.json", encode(report))
        for table in ("metrics", "groups"):
            write_csv(archive, table, report[table], report["metrics"][0].keys())
        write_csv(archive, "settings", report["settings"], ["setting", "baseline", "candidate"])
