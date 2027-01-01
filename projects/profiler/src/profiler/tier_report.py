"""Compare eligible captures within each frontend before checking for shared gains."""

from tt_trace.benchmarks import XLA_MODES, metric, xla_mode_warning
from tt_trace.campaigns import (
    benchmark_frontend,
    configuration,
    read_campaign,
    share_frontend,
    store_path,
)
from tt_trace.checks import cosine_summary, read_checks
from tt_trace.ranking import candidates, workload

from .campaign import checked_suite


def captures(folder, state, *, refresh=False):
    for stage in state["stages"]:
        if not stage.get("suite"):
            continue
        path = checked_suite(folder.parents[1], stage)
        for run, meta, reasons in candidates(path):
            checks = read_checks(run)
            if refresh:
                from .compare import refresh_cosines

                refresh_cosines(run, meta, checks)
            yield {
                **meta,
                **cosine_summary(meta, checks),
                "key": run.name,
                "stage": stage["id"],
                "excluded": reasons,
            }


def measurement(meta):
    peak = meta.get("peak_host_rss_bytes")
    reserved = meta.get("provenance", {}).get("reservation_gib")
    span = metric(meta, "step", "span_cycles")
    return {
        "stage": meta["stage"],
        "key": meta["key"],
        "run_id": meta.get("run_id"),
        "frontend": meta.get("frontend"),
        "stack": meta.get("stack"),
        "execution": meta.get("execution"),
        "optimization_level": meta.get("optimizations", {}).get("optimization_level", 0),
        "tt_mode": meta.get("tt_mode"),
        "experiment": meta["experiment"],
        "size": meta.get("size"),
        "backward": meta.get("backward"),
        "noc": meta.get("noc"),
        "cycles": span.get("median"),
        "timed_steps": span.get("covered"),
        "measured_steps": meta.get("measured_steps"),
        "numeric_pass": meta.get("numeric_pass"),
        "min_output_cosine": meta.get("min_output_cosine"),
        "min_parameter_cosine": meta.get("min_parameter_cosine"),
        "training_quality": meta.get("training_quality"),
        "fallbacks": len(meta["fallbacks"]) if isinstance(meta.get("fallbacks"), list) else None,
        "peak_rss_gib": peak / 2**30 if peak is not None else None,
        "reservation_gib": reserved,
        "overrun": peak > reserved * 2**30 if peak is not None and reserved else None,
        "excluded": meta["excluded"],
        "error": meta.get("error"),
        "baseline": None,
        "baseline_tt_mode": None,
        "baseline_optimization_level": None,
        "baseline_cycles": None,
        "baseline_excluded": [],
        "saved_pct": None,
        "comparison": "unpaired",
    }


def compare(row, meta, base):
    row["baseline"] = base.get("run_id")
    row["baseline_tt_mode"] = base.get("tt_mode")
    row["baseline_optimization_level"] = base.get("optimizations", {}).get("optimization_level", 0)
    row["baseline_cycles"] = metric(base, "step", "span_cycles").get("median")
    row["baseline_excluded"] = base["excluded"]
    if warning := xla_mode_warning(base, meta):
        row["comparison"] = warning
    elif meta["excluded"] or base["excluded"]:
        row["comparison"] = "ineligible candidate" if meta["excluded"] else "ineligible control"
    elif workload(meta) != workload(base):
        row["comparison"] = "unmatched workloads"
    else:
        saved = row["baseline_cycles"] - row["cycles"]
        row["saved_pct"] = 100 * saved / row["baseline_cycles"]
        row["comparison"] = "faster" if saved > 0 else "slower" if saved < 0 else "unchanged"


def comparisons(spec, records, baseline=None, *, baseline_spec=None):
    current = {(m["stage"], m["key"]): m for m in records}
    prior = {(m["stage"], m["key"]): m for m in baseline or []}
    controls = spec["controls"]
    both = benchmark_frontend(spec) == "both" and (
        baseline_spec is None or benchmark_frontend(baseline_spec) == "both"
    )
    rows = []
    pairs = {}
    for (stage, key), meta in current.items():
        row = measurement(meta)
        rows.append(row)
        if baseline is not None:
            base = prior.get((stage, key))
            if base is None:
                row["comparison"] = "missing baseline"
        else:
            prefix = key.rpartition("--")[0]
            base = current.get((stage, prefix + "--control")) if prefix else None
            if base is meta or stage in controls.values():
                row["comparison"] = "control"
                continue
            if not base and stage in controls:
                base = current.get((controls[stage], key))
                if not base:
                    row["comparison"] = "missing control"
        if base:
            compare(row, meta, base)
        if both and stage not in controls.values():
            pairs.setdefault((row["experiment"], row["size"], row["backward"]), {})[
                row["frontend"]
            ] = (row, meta)
    for pair in pairs.values():
        outcome = "insufficient evidence"
        controlled = {stage.split("-")[0] for stage in controls}
        if baseline_spec:
            controlled.update(stage.split("-")[0] for stage in baseline_spec["controls"])
        if controlled == {"xla"}:
            outcome = "XLA only; transfer comparison unsupported"
        elif controlled == {"crank"}:
            outcome = "Crank only; transfer comparison unsupported"
        elif "xla" in pair and "crank" in pair:
            xla, crank = pair["xla"], pair["crank"]
            if controlled and xla[1].get("provenance", {}).get("performance_patches") != crank[
                1
            ].get("provenance", {}).get("performance_patches"):
                outcome = "different patch selections"
            elif all(v[0]["saved_pct"] is not None for v in (xla, crank)):
                if any(
                    xla[1].get(k) != crank[1].get(k) for k in ("model_sha256", "fixture_sha256")
                ):
                    outcome = "different fixtures or models"
                elif xla[0]["saved_pct"] <= 0:
                    outcome = "no XLA gain"
                else:
                    outcome = "faster on both" if crank[0]["saved_pct"] > 0 else "XLA gain only"
        for row, _ in pair.values():
            row["transfer"] = outcome
    return rows


def report(folder, baseline_id=None, *, refresh=False):
    state = read_campaign(folder)
    spec = configuration(folder, state)
    if "tier" not in spec:
        raise ValueError("Choose a benchmark ID")
    if refresh and state["status"] != "completed":
        raise ValueError("Choose a completed benchmark to refresh cosines")
    baseline = None
    prior_spec = None
    if baseline_id:
        other = store_path(folder.parents[1], "campaigns", baseline_id, linked=True)
        prior = read_campaign(other)
        prior_spec = configuration(other, prior)
        if (
            other == folder
            or prior["status"] != "completed"
            or prior_spec.get("tier") != spec["tier"]
        ):
            raise ValueError("Choose another completed benchmark of the same tier")
        if not share_frontend(spec, prior_spec):
            raise ValueError("Choose a baseline with a shared frontend")
        baseline = captures(other, prior)
    return {
        "id": folder.name,
        "tier": spec["tier"],
        "frontend": benchmark_frontend(spec),
        "status": state["status"],
        "baseline": baseline_id,
        "schedules": {
            **({"shared": state["shared_schedule"]} if state.get("shared_schedule") else {}),
            **{s["id"]: s["schedule"] for s in state["stages"] if s.get("schedule")},
        },
        "comparisons": comparisons(
            spec, captures(folder, state, refresh=refresh), baseline, baseline_spec=prior_spec
        ),
    }


def summary(result):
    def number(value):
        return "?" if value is None else f"{value:.2f}"

    lines = [f"{result['tier'].title()} · {result['id']} · {result['status']}"]
    if result["baseline"]:
        lines.append(f"Baseline: {result['baseline']}")
    for name, schedule in result.get("schedules", {}).items():
        lines.append(
            f"{name} · scheduled {schedule['elapsed_s']:.2f}s "
            f"(estimate {number(schedule['estimated_s'])}s) · "
            f"slot utilization {number(schedule['slot_utilization_pct'])}% · "
            f"peak reserved {schedule['peak_reserved_gib']:.2f}/{schedule['memory_budget_gib']:.2f} GiB"
        )
    if result["tier"] != "full" and any(not row["noc"] for row in result["comparisons"]):
        lines.append("Cycle-only results are provisional. Verify gains with matched full traces.")
    for row in result["comparisons"]:
        saving = f" · savings {row['saved_pct']:+.2f}%" if row["saved_pct"] is not None else ""
        memory = f"{number(row['peak_rss_gib'])}/{number(row['reservation_gib'])} GiB"
        if row["overrun"]:
            memory += " OVER"
        if row["overrun"] is None:
            memory += " incomplete"
        cycles = str(row["cycles"] or "—")
        if row["baseline_cycles"]:
            cycles = f"{row['baseline_cycles']} → {cycles}"
        checks = {True: "pass", False: "fail", None: "unknown"}[row["numeric_pass"]]
        cosines = ""
        for key, label in (("min_output_cosine", "output"), ("min_parameter_cosine", "parameter")):
            if row.get(key) is not None:
                cosines += f"min {label} cosine {row[key]:.10g} · "
        execution = XLA_MODES.get(row["tt_mode"], row["execution"] or "—")
        if row.get("optimization_level") is not None:
            level = row["optimization_level"]
            prior = row.get("baseline_optimization_level")
            execution += f" · O{prior} → O{level}" if prior not in (None, level) else f" · O{level}"
        lines.append(
            f"{row['stage']} {row['key']} · {execution} · {cycles} cycles · "
            f"timed {row['timed_steps'] or 0}/{row['measured_steps'] or '?'} · "
            f"{row['comparison']}{saving} · checks {checks} · "
            f"{cosines}gradients {row['training_quality'] or '—'} · fallbacks {row['fallbacks'] if row['fallbacks'] is not None else '?'} · "
            f"RSS {memory}"
            + (f" · {row['transfer']}" if row.get("transfer") else "")
            + (" · " + ", ".join(row["excluded"]) if row["excluded"] else "")
            + (
                " · control: " + ", ".join(row["baseline_excluded"])
                if row["baseline_excluded"]
                else ""
            )
            + (f" · {row['error']}" if row["error"] else "")
        )
    return "\n".join(lines)
