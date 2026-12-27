"""Rank measured device spans independently of suite and variant labels."""

from collections import defaultdict
from pathlib import Path

from .artifacts import load, run_id, save, saved_profile, suite_lock
from .benchmarks import metric
from .campaigns import read_campaign, store_path
from .checks import read_checks
from .patches import categories
from .ranking import candidates, fingerprint, workload
from .reports import bundle


def pins(output):
    marker = Path(output) / "campaigns/selections.json"
    return load(marker) if marker.is_file() else {}


def pin(output, row, role):
    if role not in ("baseline", "preferred") or row["excluded"]:
        raise ValueError("Choose a passing result and a selection role")
    root = Path(output) / "campaigns"
    if root.is_symlink():
        raise ValueError("Invalid selection store")
    root.mkdir(parents=True, exist_ok=True)
    with suite_lock(root):
        saved = pins(output)
        group = saved.setdefault(row["group"], {})
        if group.get(role) == row["run_id"]:
            group.pop(role)
        else:
            group[role] = row["run_id"]
        save(root / "selections.json", saved)


def preset(row):
    if row["excluded"]:
        raise ValueError("Cannot promote an excluded capture")
    meta = load(Path(row["path"]) / "manifest.json")
    if meta.get("run_id") != row["run_id"] or fingerprint(workload(meta)) != row["group"]:
        raise ValueError("Capture changed; refresh results")
    data = saved_profile(meta)
    if "profiles" not in data:
        data = {"version": 1, "profiles": [data]}
    return {**data, "workers": 1}


def entries(output, campaign=None):
    if campaign:
        state = read_campaign(store_path(output, "campaigns", campaign))
        roots = [
            store_path(output, "suites", s["suite"]) for s in state["stages"] if s.get("suite")
        ]
    else:
        roots = [
            p.parent
            for pattern in ("*/*/manifest.json", "suites/*/suite.json")
            for p in output.glob(pattern)
            if p.resolve() == p
        ]
    for folder in sorted(roots):
        try:
            state = load(folder / "suite.json") if (folder / "suite.json").is_file() else {}
            for path, meta, reasons in candidates(folder):
                info = meta.get("provenance", {})
                patches = info.get("performance_patches", {})
                stats = metric(meta, "step", "span_cycles")
                job = state.get("models", {}).get(path.name, {})
                tests = read_checks(path)
                errors = [
                    r["relative_l2"]
                    for r in tests.get("tensors", [])
                    if r.get("relative_l2") is not None
                ]
                work = workload(meta)
                yield {
                    "run_id": run_id(path),
                    "path": str(path),
                    "suite": state.get("suite_id"),
                    "model": meta.get("experiment"),
                    "variant": meta.get("variant"),
                    "size": meta.get("size"),
                    "mode": "inference" if meta.get("backward") == "none" else "training",
                    "capture": "full"
                    if work["noc"]
                    else "screen"
                    if work["device_timing"]
                    else "minimal",
                    "precision": meta.get("precision"),
                    "fidelity": work["math_fidelity"],
                    "group": fingerprint(work),
                    "workload": work,
                    "build_id": info.get("build_id"),
                    "patches": patches.get("sets", []),
                    "patch_categories": categories(info),
                    "patch_sha256": patches.get("sha256"),
                    "archived": bool(meta.get("archive")),
                    "settings": meta.get("optimizations", {}),
                    "effective_settings": meta.get("effective_settings"),
                    "status": meta.get("status"),
                    "numeric_pass": meta.get("numeric_pass"),
                    "max_relative_l2": max(errors, default=None),
                    "training_quality": meta.get("training_quality"),
                    "fallbacks": meta.get("fallbacks"),
                    "peak_host_rss_bytes": meta.get("peak_host_rss_bytes"),
                    "elapsed_s": job.get("elapsed_s"),
                    "packing_ns": meta.get("input_packing", {}).get("host_ns"),
                    "span_cycles": stats.get("median"),
                    "min": stats.get("min"),
                    "max": stats.get("max"),
                    "covered": stats.get("covered"),
                    "steps": stats.get("steps"),
                    "cycles": metric(meta, "step", "cycles").get("median"),
                    "calls": metric(meta, "step", "calls").get("median"),
                    "host_ns": metric(meta, "step", "host_ns").get("median")
                    if work["workers"] == 1
                    else None,
                    "excluded": reasons,
                    "rank": None,
                }
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            continue


def leaderboard(output, *, campaign=None, model=None, size=None, include_excluded=False, target=90):
    if not 0 <= target <= 100:
        raise ValueError("Target must be a percentage from 0 to 100")
    choices = pins(output)
    groups = defaultdict(list)
    for row in entries(Path(output).resolve(), campaign):
        if (model and row["model"] != model) or (size and row["size"] != size):
            continue
        if include_excluded or not row["excluded"]:
            groups[row["group"]].append(row)
    result = []
    for key, rows in groups.items():
        eligible = sorted((r for r in rows if not r["excluded"]), key=lambda r: r["span_cycles"])
        native = next((r for r in eligible if not r["patches"]), None)
        pinned = choices.get(key, {})
        base = next((r for r in eligible if r["run_id"] == pinned.get("baseline")), None)
        if "baseline" not in pinned:
            base = next(
                (
                    r
                    for r in rows
                    if not r["excluded"]
                    and not r["patches"]
                    and (r["variant"] or "").split("--")[-1] == "control"
                ),
                None,
            )
        for patched in (False, True):
            for rank, row in enumerate((r for r in eligible if bool(r["patches"]) == patched), 1):
                row["rank"] = rank
        for r in rows:
            r["preferred"] = pinned.get("preferred") == r["run_id"]
            r["target_pct"] = target
            for role, reference in (("baseline", base), ("native", native)):
                r[role + "_id"] = reference["run_id"] if reference else None
                r[role + "_saved_pct"] = (
                    100 * (1 - r["span_cycles"] / reference["span_cycles"])
                    if reference and r["rank"]
                    else None
                )
            r["target_cycles"] = base["span_cycles"] * (100 - target) / 100 if base else None
            r["remaining_cycles"] = (
                max(0, r["span_cycles"] - r["target_cycles"]) if base and r["rank"] else None
            )
            result.append(r)
    return sorted(
        result,
        key=lambda r: (
            r["model"] or "",
            r["size"] or 0,
            r["capture"],
            r["group"],
            bool(r["patches"]),
            r["rank"] or float("inf"),
        ),
    )


def export(rows, path):
    bundle(path, {"version": 1, "results": rows}, ["results"])
