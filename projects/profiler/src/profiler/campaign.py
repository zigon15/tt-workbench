"""Validate, freeze and materialize an ordered campaign of ordinary suites."""

from pathlib import Path

from tt_trace.artifacts import load, model_path, new_folder, save, validate_variant
from tt_trace.campaigns import store_path
from tt_trace.leaderboard import pins
from tt_trace.ranking import fingerprint, winners

from .api import resolve_job
from .config import DEFAULT_WORKERS, TOLERANCES
from .jobs import now
from .patches import read_series
from .provenance import inspect_sources, require_clean
from .sweeps import confirmation, expand_sweeps


def normalize(data, output):
    job = resolve_job(data, output)
    if job.suite is None:
        raise ValueError("Campaign stages require a suite preset")
    return {"workers": DEFAULT_WORKERS, **job.suite, "profiles": [p.preset() for p in job.profiles]}


def materialize(stage, output, previous, *, preview=False, record=None):
    if "confirm" in stage:
        screen = previous[stage["confirm"]]
        if preview:
            if any(
                p["noc"] or not p["device_timing"] or p["backward"] != "none"
                for p in screen["profiles"]
            ):
                raise ValueError("Confirmation needs a TT-Sim inference screen")
            data = {
                **screen,
                "workers": DEFAULT_WORKERS,
                "profiles": [
                    {**p, "steps": 3, "warmup": 1, "noc": True} for p in screen["profiles"]
                ],
            }
        else:
            data = confirmation(screen)
    else:
        if "from" in stage:
            source = previous[stage["from"]]
            if preview:
                data = source
                if stage.get("variant"):
                    profiles = [p for p in data["profiles"] if p.get("variant") == stage["variant"]]
                    if not profiles:
                        raise ValueError("Unknown source variant")
                    data = {**data, "profiles": profiles}
            else:
                data, ids = winners(
                    source,
                    variant=stage.get("variant"),
                    selections=pins(output),
                    role=stage.get("selection", "fastest"),
                )
                if record is not None:
                    record["selected"] = ids
        else:
            data = stage["config"]
        if "patches" in stage:
            data = {**data, "performance_patches": stage["patches"]}
            data.pop("patch_snapshot", None)
        rows = [{**p, **stage.get("set", {})} for p in data["profiles"]]
        if stage.get("screen"):
            for p in rows:
                if (
                    p.get("backend") != "ttsim"
                    or p.get("backward") != "none"
                    or any(
                        p.get(k, v) != v
                        for k, v in TOLERANCES[p.get("precision", "bfloat16")].items()
                    )
                ):
                    raise ValueError("Screening requires TT-Sim inference and default tolerances")
                p.update(device_timing=True, noc=False, warmup=1, steps=1)
        data = {**data, "profiles": rows}
        if stage.get("sweeps"):
            data = expand_sweeps(data, stage["sweeps"])
        if stage.get("sweeps") or stage.get("screen"):
            data["workers"] = DEFAULT_WORKERS
    if "workers" in stage:
        data = {**data, "workers": stage["workers"]}
    return normalize({**data, "name": stage["id"]}, output)


def validate(path, output):
    """Read external presets once. Only static JSON, no command strings or expressions."""
    path = Path(path)
    spec = load(path)
    if (
        not isinstance(spec, dict)
        or spec.get("version") != 1
        or spec.keys() - {"version", "name", "stages", "min_free_gib", "build_free_gib"}
    ):
        raise ValueError("Expected a version 1 campaign")
    if not isinstance(spec.get("name"), str) or not spec["name"].strip():
        raise ValueError("Campaign needs a name")
    for key, default in (("min_free_gib", 24), ("build_free_gib", 36)):
        value = spec.setdefault(key, default)
        if type(value) is not int or value < 0:
            raise ValueError(f"Invalid {key}")
    if not isinstance(spec.get("stages"), list) or not spec["stages"]:
        raise ValueError("Campaign needs stages")
    previews = {}
    for stage in spec["stages"]:
        if not isinstance(stage, dict) or stage.keys() - {
            "id",
            "config",
            "from",
            "variant",
            "selection",
            "confirm",
            "screen",
            "workers",
            "sweeps",
            "patches",
            "set",
        }:
            raise ValueError("Unknown campaign stage field")
        key = stage.get("id")
        validate_variant(key)
        if key in previews or len(stage.keys() & {"config", "from", "confirm"}) != 1:
            raise ValueError("Use unique stage IDs and exactly one of config, from or confirm")
        if "config" in stage:
            data = stage["config"]
            if isinstance(data, str):
                data = load(path.parent / data)
            stage["config"] = normalize(data, output)
        elif stage.get("confirm", stage.get("from")) not in previews:
            raise ValueError("Choose an earlier stage")
        if "confirm" in stage and stage.keys() - {"id", "confirm", "workers"}:
            raise ValueError("Only workers may override a confirmation")
        if "variant" in stage:
            validate_variant(stage["variant"])
            if "from" not in stage:
                raise ValueError("A variant needs a source stage")
        if "selection" in stage and (
            "from" not in stage
            or "variant" in stage
            or stage["selection"] not in ("fastest", "preferred", "baseline")
        ):
            raise ValueError("Use fastest, preferred or baseline with a source stage")
        if (
            not isinstance(stage.get("sweeps", []), list)
            or type(stage.get("screen", False)) is not bool
        ):
            raise ValueError("Expected a sweep list and boolean screen")
        if not isinstance(stage.get("set", {}), dict):
            raise TypeError("Expected a settings object")
        try:
            previews[key] = materialize(stage, output, previews, preview=True)
        except ValueError as exc:
            # A winner can have a different optimization level from other trials.
            if "from" not in stage or "variant" in stage:
                raise ValueError(f"{key}: {exc}") from exc
            source = previews[stage["from"]]
            for p in source["profiles"]:
                try:
                    previews[key] = materialize(
                        stage, output, {stage["from"]: {**source, "profiles": [p]}}, preview=True
                    )
                    break
                except ValueError:
                    continue
            else:
                raise ValueError(f"{key}: {exc}") from exc
    return spec, previews


def create(path, output, *, allow_dirty=False):
    from .campaign_runner import estimates
    from .scheduler import worker_count

    spec, previews = validate(path, output)
    tt = any(data["profiles"][0]["backend"] == "ttsim" for data in previews.values())
    repos = inspect_sources(tt, output)[0]
    require_clean(repos, allow_dirty)
    stages = []
    if (output / "campaigns").is_symlink():
        raise ValueError("Invalid campaign store")
    for key, data in previews.items():
        patch = read_series(data, output)[0]["sha256"] if data.get("performance_patches") else None
        job = resolve_job(data, output)
        workers = worker_count(job.profiles, data["workers"])
        stages.append(
            {
                "id": key,
                "status": "queued",
                "profiles": len(data["profiles"]),
                "patch": patch,
                "estimate": estimates(output, job.profiles, workers),
            }
        )
    folder = new_folder(output, "campaigns", spec["name"])
    for name in ("presets", "exports"):
        (folder / name).mkdir()
    save(folder / "configuration.json", spec)
    save(
        folder / "campaign.json",
        {
            "version": 1,
            "id": folder.name,
            "name": spec["name"],
            "created_at": now(),
            "configuration_sha256": fingerprint(spec),
            "sources": repos,
            "status": "queued",
            "stages": stages,
        },
    )
    return folder


def checked_suite(output, stage):
    folder = store_path(output, "suites", stage["suite"])
    suite = load(folder / "suite.json")
    if (
        suite.get("suite_id") != folder.name
        or suite.get("source_changed")
        or suite.get("mixed_revisions")
    ):
        raise ValueError(f"Unstable suite: {folder.name}")
    if stage.get("identity") and stage["identity"] != identity(folder):
        raise ValueError(f"Suite changed since checkpoint: {folder.name}")
    return folder


def identity(folder):
    state = load(folder / "suite.json")
    results = []
    for key, job in state["models"].items():
        file = model_path(folder, key, job) / "manifest.json"
        if file.resolve() != file:
            raise ValueError("Linked campaign result")
        if file.exists():
            meta = load(file)
            for field in ("archive", "name", "description"):
                meta.pop(field, None)
            results.append(fingerprint(meta))
    return fingerprint(
        [load(folder / "configuration.json"), state["models"], state["provenance"], results]
    )
