"""Validate, freeze and materialize an ordered campaign of ordinary suites."""

from pathlib import Path

from tt_trace.artifacts import load, model_path, new_folder, save, validate_variant
from tt_trace.campaigns import store_path
from tt_trace.leaderboard import pins
from tt_trace.ranking import fingerprint, matches, winners

from . import scheduler, workspace
from .api import resolve_job
from .config import SCHEDULING, TOLERANCES, default_workers, validate_scheduling
from .jobs import now
from .matrix import preview as preview_matrix
from .patches import read_series
from .provenance import inspect_sources, require_clean
from .sweeps import confirmation, expand_sweeps, trial_group


def normalize(data, output):
    job = resolve_job(data, output)
    if job.suite is None:
        raise ValueError("Campaign stages require a suite preset")
    return {
        "workers": default_workers(job.suite),
        **job.suite,
        "profiles": [p.preset() for p in job.profiles],
    }


def forecast(rows, confirm):
    """Representative rows for estimating counts only, never for promotion."""
    groups = {}
    for p in rows:
        groups.setdefault(trial_group(p, separate_sweeps=confirm), []).append(p)
    selected = []
    for trials in groups.values():
        if confirm:
            ordinary = [p for p in trials if (p.get("variant") or "").split("--")[-1] != "control"]
            selected.extend(ordinary[:3])
            selected.extend(p for p in trials if p not in ordinary)
        else:
            selected.append(trials[0])
    return selected


def materialize(stage, output, previous, *, preview=False, record=None, estimate=False):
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
                "workers": screen["workers"]
                if screen.get("adaptive_workers")
                else default_workers(screen),
                "profiles": [
                    {**p, "steps": 3, "warmup": 1, "noc": True} for p in screen["profiles"]
                ],
            }
            if estimate:
                data["profiles"] = forecast(data["profiles"], True)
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
                    where=stage.get("where"),
                )
                if record is not None:
                    record["selected"] = ids
        else:
            data = stage["config"]
        if "patches" in stage:
            data = {**data, "performance_patches": stage["patches"]}
            data.pop("patch_snapshot", None)
        rows = [
            {**p, **stage.get("set", {})}
            for p in data["profiles"]
            if matches(p, stage.get("where"))
        ]
        # Normalizing a TT-XLA preset supplies its executor even when the user
        # omitted it. A frontend override must not pass it to a Crank worker.
        overrides = stage.get("set", {})
        if overrides.get("frontend") == "crank" and "tt_mode" not in overrides:
            for row in rows:
                row.pop("tt_mode", None)
        if not rows:
            raise ValueError("No source profiles match the stage filter")
        if estimate and "from" in stage:
            rows = forecast(rows, False)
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
        if "matrix" in stage:
            matrix = {**stage["matrix"], "screen": stage.get("screen", False)}
            result = preview_matrix(data, matrix, output, estimate=False)
            if result["rejected"]:
                raise ValueError(f"Invalid campaign matrix: {result['rejected'][0]}")
            data = result["suite"]
    if "from" in stage:
        # A saved winner is a serial reference. A follow-up uses its own policy.
        data = {k: v for k, v in data.items() if k not in SCHEDULING}
        data["workers"] = 1
    inherited = data.get("adaptive_workers", False)
    if stage.get("adaptive_workers") is False:
        data.pop("ram_target", None)
    data.update({k: stage[k] for k in SCHEDULING if k in stage})
    search = stage.get("screen") or stage.get("sweeps") or "matrix" in stage
    mode_changed = data.get("adaptive_workers", False) != inherited
    if "workers" not in stage and (
        (search and not data.get("adaptive_workers")) or (mode_changed and "config" not in stage)
    ):
        data["workers"] = default_workers(data)
    return normalize({**data, "name": stage["id"]}, output)


def validate(path, output):
    """Read external presets once. Only static JSON, no command strings or expressions."""
    path = Path(path)
    return validate_spec(load(path), output, path.parent)


def validate_spec(spec, output, directory):
    if (
        not isinstance(spec, dict)
        or spec.get("version") != 1
        or spec.keys()
        - {
            "version",
            "name",
            "stages",
            "min_free_gib",
            "build_free_gib",
            "overlap",
            "async_reports",
            *SCHEDULING,
        }
    ):
        raise ValueError("Expected a version 1 campaign")
    if not isinstance(spec.get("name"), str) or not spec["name"].strip():
        raise ValueError("Campaign needs a name")
    validate_scheduling(spec)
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
            *SCHEDULING,
            "sweeps",
            "patches",
            "set",
            "where",
            "matrix",
        }:
            raise ValueError("Unknown campaign stage field")
        key = stage.get("id")
        validate_variant(key)
        if key in previews or len(stage.keys() & {"config", "from", "confirm"}) != 1:
            raise ValueError("Use unique stage IDs and exactly one of config, from or confirm")
        for field in SCHEDULING:
            if field in spec and not (
                field == "ram_target" and stage.get("adaptive_workers") is False
            ):
                stage.setdefault(field, spec[field])
        if "config" in stage:
            data = stage["config"]
            if isinstance(data, str):
                data = load(workspace.pinned_file(directory / data))
            if isinstance(data, dict) and "workers" not in data and "adaptive_workers" in stage:
                data = {**data, "workers": default_workers(stage)}
            stage["config"] = normalize(data, output)
        elif stage.get("confirm", stage.get("from")) not in previews:
            raise ValueError("Choose an earlier stage")
        if "confirm" in stage and stage.keys() - {"id", "confirm", *SCHEDULING}:
            raise ValueError("Only scheduling may override a confirmation")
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
        if not isinstance(stage.get("set", {}), dict) or not isinstance(
            stage.get("where", {}), dict
        ):
            raise TypeError("Expected settings and filters to be objects")
        if "matrix" in stage and (
            not isinstance(stage["matrix"], dict)
            or "screen" in stage["matrix"]
            or "sweeps" in stage
        ):
            raise ValueError("Use matrix or sweeps, with screen at stage level")
        try:
            previews[key] = materialize(stage, output, previews, preview=True)
            if previews[key].get("performance_patches"):
                read_series(previews[key], output)
        except ValueError as exc:
            raise ValueError(f"{key}: {exc}") from exc
    # Validate all possible inputs first, including variants outside the
    # preview shortlist. Actual promotion always uses the captured manifests.
    estimates = {}
    for stage in spec["stages"]:
        # Confirmation operates on the projected screen count. A named source
        # variant, however, may qualify even if it is outside that projection.
        source = estimates if "confirm" in stage else previews
        estimates[stage["id"]] = materialize(stage, output, source, preview=True, estimate=True)
    frontends = {
        (p.get("frontend", "xla"), p.get("stack", "reference"))
        for data in estimates.values()
        for p in data["profiles"]
        if p["backend"] == "ttsim"
    }
    if len(frontends) > 1:
        raise ValueError("Campaign stages must share one TT frontend and stack")
    if type(spec.get("overlap", False)) is not bool:
        raise ValueError("overlap must be a boolean")
    async_reports = spec.pop("async_reports", False)
    if type(async_reports) is not bool or (async_reports and not spec.get("overlap")):
        raise ValueError("async_reports requires overlap and a boolean value")
    if spec.get("overlap"):
        caps = {data["workers"] for data in estimates.values()}
        profiles = [p for data in estimates.values() for p in resolve_job(data, output).profiles]
        if (
            len(caps) != 1
            or len(estimates) < 2
            or any(p.frontend != "xla" or p.backend != "ttsim" for p in profiles)
            or any(
                "config" not in stage or "matrix" in stage or stage.get("sweeps")
                for stage in spec["stages"]
            )
            or any(
                data.get("adaptive_workers") or data.get("fail_fast") for data in estimates.values()
            )
        ):
            raise ValueError(
                "Overlap requires independent fixed TT-XLA stages with a common static worker cap and no fail-fast"
            )
        workers = scheduler.worker_count(profiles, caps.pop())
        if workers < 2:
            raise ValueError("Overlap requires at least two eligible workers")
        spec["overlap"] = {"workers": workers}
        if async_reports:
            spec["overlap"]["async_reports"] = True
        for stage in spec["stages"]:
            stage["shared_queue"] = True
    return spec, estimates


def create(path, output, *, allow_dirty=False):
    return freeze(*validate(path, output), output, allow_dirty=allow_dirty)


def freeze(spec, previews, output, *, allow_dirty=False):
    """Checkpoint validated stages. Tiered benchmarks can group independent campaigns."""
    from .campaign_runner import estimate_history, estimates
    from .scheduler import worker_count

    jobs = {key: resolve_job(data, output) for key, data in previews.items()}
    stacks = dict.fromkeys(
        job.profiles[0].source_stack for job in jobs.values() if job.profiles[0].backend == "ttsim"
    )
    sources = {}
    for stack in stacks or [None]:
        workspace.check_stack(stack)
        sources[stack] = inspect_sources(stack, output)[0]
        require_clean(sources[stack], allow_dirty)
    stack = next(iter(sources))
    isolation = workspace.current()
    if isolation:
        if allow_dirty != isolation["dirty"] or any(
            src["workbench"]["commit"] != isolation["commit"] for src in sources.values()
        ):
            raise ValueError("Benchmark workspace changed before freeze")
        spec = {**spec, "isolation": isolation}
    stages = []
    if (output / "campaigns").is_symlink():
        raise ValueError("Invalid campaign store")
    history = estimate_history(output)
    pooled = {s["id"] for s in spec["stages"] if s.get("shared_queue")}
    for key, data in previews.items():
        kinds = {}
        patch = (
            read_series(data, output, kinds=kinds)[0]["sha256"]
            if data.get("performance_patches")
            else None
        )
        job = jobs[key]
        workers = worker_count(
            job.profiles, data["workers"], adaptive=data.get("adaptive_workers", False)
        )
        if key in pooled:
            workers = spec["overlap"]["workers"]
        stages.append(
            {
                "id": key,
                **({"shared_queue": True} if key in pooled else {}),
                **({"source_stack": job.profiles[0].source_stack} if len(sources) > 1 else {}),
                "status": "queued",
                "profiles": len(data["profiles"]),
                "patch": patch,
                "patch_categories": kinds,
                "estimate": estimates(output, job.profiles, workers, history=history),
            }
        )
    folder = new_folder(output, "campaigns", spec["name"])
    if isolation:
        workspace.pin_campaign(folder)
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
            **({"tier": spec["tier"]} if "tier" in spec else {}),
            **({"isolation": isolation} if isolation else {}),
            **({"frontend": spec["frontend"]} if "frontend" in spec else {}),
            **({"overlap": spec["overlap"]} if pooled else {}),
            **({"stack_sources": sources} if len(sources) > 1 else {}),
            "sources": sources[stack],
            "source_stack": stack,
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
