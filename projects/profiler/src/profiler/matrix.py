"""Bounded, deterministic sweep previews using the same validation as a real suite."""

from itertools import product
from math import prod

from tt_trace.ranking import fingerprint

from .api import resolve_job
from .config import TOLERANCES, default_workers
from .optimizations import OPTIONS
from .patches import normalize_selection
from .scheduler import worker_count
from .sweeps import expand_sweeps

LIMIT = 4096


def combinations(spec):
    mode = spec["mode"]
    if mode == "explicit":
        variants = spec.get("variants")
        if not isinstance(variants, list) or not variants:
            raise ValueError("Provide a list of explicit changes")
        return variants
    axes = spec.get("axes")
    if mode not in ("one", "all") or not isinstance(axes, dict) or not axes:
        raise ValueError("Choose at least one compiler setting")
    if any(not isinstance(v, list) or not v for v in axes.values()):
        raise ValueError("Choose values for every setting")
    if mode == "one":
        return [{}] + [{k: x} for k, values in axes.items() for x in values]
    if prod(map(len, axes.values())) > LIMIT:
        raise ValueError(f"Reduce combinations to {LIMIT} or fewer")
    return [dict(zip(axes, values, strict=True)) for values in product(*axes.values())]


def preview(data, spec, output, *, estimate=True):
    if (
        not isinstance(spec, dict)
        or not spec.get("mode")
        or type(spec.get("screen", True)) is not bool
        or spec.keys() - {"mode", "axes", "variants", "templates", "screen"}
    ):
        raise ValueError("Invalid sweep specification")
    if "profiles" not in data:
        data = {"version": 1, "profiles": [data]}
    data = normalize_selection(data)
    original = resolve_job(data, output)
    rows = []
    for p in original.profiles:
        if p.backend != "ttsim" or p.backward != "none" or p.tolerances != TOLERANCES[p.precision]:
            raise ValueError("Choose TT-Sim inference with default numerical limits")
        row = p.preset()
        if spec.get("screen", True):
            row.update(noc=False, device_timing=True, warmup=1, steps=1)
        elif not p.device_timing:
            raise ValueError("Choose Benchmark or Full capture for a timed sweep")
        rows.append(row)
    base = {**data, "profiles": rows, "workers": data.get("workers", default_workers(data))}
    if spec["mode"] == "template":
        if not spec.get("templates"):
            raise ValueError("Choose a sweep template")
        generated = expand_sweeps(base, spec["templates"])["profiles"]
    else:
        trials = combinations(spec)
        if len(trials) * len(rows) > LIMIT:
            raise ValueError(f"Reduce combinations to {LIMIT} or fewer")
        generated = []
        for row in rows:
            for i, changes in enumerate(trials):
                if not isinstance(changes, dict) or changes.keys() - OPTIONS.keys() - {
                    "tt_mode",
                    "variant",
                }:
                    raise ValueError("Use only compiler settings, tt_mode and variant")
                label = changes.get("variant", "control" if not changes else f"trial-{i + 1}")
                p = {**row, **changes, "variant": f"{row.get('variant', 'default')}--{label}"}
                generated.append({k: v for k, v in p.items() if v is not None})
    if len(generated) > LIMIT:
        raise ValueError(f"Reduce combinations to {LIMIT} or fewer")
    seen = set()
    accepted = []
    rejected = []
    for row in generated:
        try:
            if row.get("compiler_perf_metrics") or row.get("optimizer_decision_trace"):
                raise ValueError("Collect diagnostics in a separate suite")
            p = resolve_job({**base, "profiles": [row]}, output).profiles[0]
            settings = p.preset()
            for k in ("variant", "name", "description"):
                settings.pop(k, None)
            identity = fingerprint(settings)
            if spec["mode"] != "template" and identity in seen:
                raise ValueError("Duplicate resolved settings")
            seen.add(identity)
            accepted.append(p.preset())
        except ValueError as exc:
            rejected.append({"variant": row["variant"], "reason": str(exc)})
    suite = {**base, "profiles": accepted}
    cost = None
    if accepted:
        job = resolve_job(suite, output)
        if estimate:
            from .campaign_runner import estimates

            workers = worker_count(
                job.profiles, suite["workers"], adaptive=suite.get("adaptive_workers", False)
            )
            cost = estimates(output, job.profiles, workers)
    return {"suite": suite, "generated": len(generated), "rejected": rejected, "estimate": cost}
