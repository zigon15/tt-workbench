"""Prepare and finalize a capture or suite, including its source identity."""

import time
from dataclasses import dataclass, field
from datetime import UTC, datetime

from tt_trace.artifacts import WORKSPACE, load, model_path, new_folder, new_run, save, saved_suite
from tt_trace.history import PURPOSES, diagnostic, purpose_id

from . import scheduler, workspace
from .build import BUILD_RECORD, build_lock, prepare_stack, stack_root
from .capture import CAPTURE_ERRORS, capture, record_failure
from .config import DEFAULT_RAM_TARGET, default_workers
from .events import Failure, Preparing, Result, RunStarted, SuiteReport, SuiteStarted
from .patches import archive, verify_stack
from .provenance import dirty_names, inspect_sources, require_clean, save_patches


def now():
    return datetime.now(UTC).isoformat(timespec="seconds")


def capture_context(
    output, source, suite, campaign, purpose=None, investigation=None, *, profiles=(), rerun=None
):
    tier = campaign.spec.get("tier") if campaign else None
    branch = workspace.origin() or source.get("branch")
    experimental = output.name == "experiments"
    purpose = purpose_id(purpose)
    if purpose is not None and purpose not in PURPOSES:
        raise ValueError("Unknown capture purpose")
    prior = rerun
    if not prior and suite and suite.get("retry_of"):
        prior = saved_suite(output, suite["retry_of"])
    if prior and (prior / "suite.json").is_file():
        old = load(prior / "suite.json").get("provenance", {})
        inherited = purpose_id(old.get("purpose"))
        if inherited in PURPOSES and (rerun or not purpose):
            purpose = inherited
            tier = old.get("tier")
            investigation = investigation or old.get("investigation")
    probing = any(diagnostic(vars(p)) for p in profiles)
    timed = all(p.backend == "ttsim" and p.device_timing for p in profiles)
    if purpose == "benchmark" and (experimental or probing or not timed):
        raise ValueError(
            "Performance requires a timed TT-Sim run in the official store without diagnostic probes"
        )
    if not purpose:
        if probing:
            purpose = "diagnostic"
        elif experimental:
            purpose = "candidate"
        elif tier:
            purpose = "benchmark"
        elif suite and suite.get("performance_patches"):
            purpose = "candidate"
        elif profiles and all(p.backend == "ttsim" and not p.device_timing for p in profiles):
            purpose = "verification"
        else:
            purpose = "diagnostic"
    return {
        "workspace": "snapshot" if workspace.current() else WORKSPACE.name,
        "source_branch": branch,
        "purpose": purpose,
        "tier": tier,
        "investigation": investigation
        or (suite or {}).get("name")
        or (campaign.folder.name if campaign else None),
        "control": (suite or {}).get("baseline"),
    }


def previous_attempts(folder, name, job):
    prior = dict(job)
    attempts = list(prior.pop("previous", []))
    if (model_path(folder, name, prior) / "manifest.json").is_file():
        attempts.append(prior)
    return attempts


def publish_rerun(folder, batch, state):
    """Publish just the new captures in one update, keeping old paths and IDs valid."""
    suite = load(folder / "suite.json")
    jobs = suite["models"]
    updated = False
    for name, result in state["models"].items():
        # Setup errors, skipped jobs and cancellations before launch have no
        # capture. Their diagnostics remain with the rerun batch.
        if not (batch / "models" / name / "manifest.json").is_file():
            continue
        previous = previous_attempts(folder, name, jobs[name])
        jobs[name] = {**result, "rerun_id": batch.name, "previous": previous}
        updated = True
    if not updated:
        return suite["status"]

    # Legacy suites may only carry this flag on the original suite.
    original_changed = suite.setdefault(
        "original_source_changed", suite.get("source_changed", False)
    )
    sources = []
    changed = False
    for name, job in jobs.items():
        manifest = model_path(folder, name, job) / "manifest.json"
        if not manifest.is_file():
            continue
        meta = load(manifest)
        changed |= bool(meta.get("source_changed") or (original_changed and "rerun_id" not in job))
        info = meta.get("provenance", suite.get("provenance", {}))
        sources.append((info.get("repositories"), info.get("build_id")))
    statuses = {job["status"] for job in jobs.values()}
    if changed or statuses - {"passed", "mismatch", "cancelled"}:
        status = "failed"
    elif "cancelled" in statuses:
        status = "cancelled"
    else:
        status = "mismatch" if "mismatch" in statuses else "completed"
    suite.pop("error", None)
    suite.pop("cancelled", None)
    suite.update(
        status=status,
        ended_at=state["ended_at"],
        source_changed=changed,
        mixed_revisions=any(source != sources[0] for source in sources),
    )
    save(folder / "suite.json", suite)
    return status


@dataclass
class SharedQueue:
    """Prepared under a single TT lock; no workers start during setup."""

    workers: int
    async_reports: bool = False
    builds: dict = field(default_factory=dict)
    batches: list = field(default_factory=list)

    def prepare(self, folder, profiles, repos, notify, cancelled, patches):
        options = frozenset(key for p in profiles for key in p.optimizations)
        key = (profiles[0].source_stack, patches["sha256"] if patches else None, options)
        if key not in self.builds:
            stack, tracy = prepare_stack(folder, profiles, repos, notify, cancelled, patches)
            self.builds[key] = stack, tracy, folder
        stack, tracy, original = self.builds[key]
        if original != folder:
            for name in ("build.json", "aligned-requirements.lock"):
                if (original / name).is_file():
                    (folder / name).write_bytes((original / name).read_bytes())
        return stack, tracy


def run_job(
    output,
    profiles,
    notify,
    cancelled,
    *,
    allow_dirty=False,
    suite=None,
    rerun=None,
    campaign=None,
    queue=None,
    purpose=None,
    investigation=None,
):
    tt = profiles[0].backend == "ttsim"
    crank = profiles[0].frontend == "crank"
    source_stack = profiles[0].source_stack
    repos, source_diffs = inspect_sources(source_stack, output, preview=True)
    if "error" in repos["workbench"]:
        raise ValueError(repos["workbench"]["error"])
    missing = [info["error"] for info in repos.values() if "error" in info]
    repos = {name: info for name, info in repos.items() if "error" not in info}
    require_clean(repos, allow_dirty)
    adaptive = bool(suite and suite.get("adaptive_workers"))
    requested = suite.get("workers", default_workers(suite)) if suite else 1
    workers = (
        queue.workers if queue else scheduler.worker_count(profiles, requested, adaptive=adaptive)
    )
    provenance = {
        **capture_context(
            output,
            repos["workbench"],
            suite,
            campaign,
            purpose,
            investigation,
            profiles=profiles,
            rerun=rerun,
        ),
        "repositories": repos,
        "dirty": bool(dirty_names(repos)),
        "allow_dirty": allow_dirty,
        "workers": workers,
        "started_at": now(),
    }
    if isolation := workspace.current():
        if repos["workbench"]["commit"] != isolation["commit"] or isolation["dirty"] != allow_dirty:
            raise ValueError("Isolated capture source revision changed")
        provenance["isolation"] = isolation
    if adaptive:
        provenance.update(
            adaptive_workers=True, ram_target=suite.get("ram_target", DEFAULT_RAM_TARGET)
        )
    if queue:
        if not campaign or not suite or crank or rerun or adaptive or suite.get("fail_fast"):
            raise ValueError("Shared scheduling requires independent static campaign suites")
        provenance["shared_queue"] = True
        if queue.async_reports:
            provenance["async_reports"] = True
    if not suite:
        provenance["reservation_gib"] = scheduler.reservation(profiles[0])
    if tt:
        provenance.update(frontend=profiles[0].frontend, stack=profiles[0].stack)
    # A rejected request can save its diagnostic without waiting on a live TT job.
    with build_lock(tt and not missing and not queue, campaign.waiting if campaign else None):
        if campaign:
            campaign.before_start(repos)
            provenance["campaign_id"] = campaign.folder.name
            provenance["campaign_stage"] = campaign.stage["id"]
        if suite:
            folder = (
                new_folder(rerun, "reruns", "rerun")
                if rerun
                else new_folder(output, "suites", suite.get("name") or "suite")
            )
            if rerun:
                provenance["rerun_id"] = folder.name
            config = {
                "workers": requested,
                **suite,
                "profiles": [p.preset() for p in profiles],
            }
            save(folder / "configuration.json", config)
            state = {
                "version": 1,
                "suite_id": (rerun or folder).name,
                "name": suite.get("name"),
                "description": suite.get("description"),
                "baseline": suite.get("baseline"),
                "retry_of": suite.get("retry_of"),
                "status": "running",
                "provenance": provenance,
                "models": {
                    p.key: {
                        "status": "queued",
                        **({"experiment": p.experiment, "variant": p.variant} if p.variant else {}),
                    }
                    for p in profiles
                },
            }
            if rerun:
                prior = load(rerun / "suite.json")["models"]
                for name, job in state["models"].items():
                    job["attempt"] = 1 + len(previous_attempts(rerun, name, prior[name]))
            save(folder / "suite.json", state)
            notify(
                SuiteStarted(
                    rerun or folder, workers, tuple(state["models"]), folder if rerun else None
                )
            )
        else:
            first = profiles[0]
            folder = new_run(output, first.experiment, first.backend)
            notify(Preparing(folder))
        try:
            workspace.retain(folder)
            save_patches(folder, source_diffs)
            if cancelled():
                raise KeyboardInterrupt
            if missing:
                setup = "tt-profile build crank" if crank else "python3 scripts/bootstrap.py"
                if source_stack == "aligned":
                    setup += " --stack aligned"
                raise ValueError(f"Missing TT sources. Run {setup}. " + "; ".join(missing))
            patches = None
            if suite and suite.get("performance_patches"):
                from .build_cache import automatic
                from .patches import CACHE
                from .provenance import ALIGNED_ROOT

                kinds = {}
                patches = archive(suite, output, folder, kinds=kinds)
                if not crank:
                    cache = (
                        ALIGNED_ROOT / "cache/performance" if source_stack == "aligned" else CACHE
                    )
                    automatic(cache, output, patches["sha256"], notify)
                # Metadata stays outside the build inputs so moving a set keeps its build ID.
                provenance["patch_categories"] = kinds
                provenance["performance_patches"] = patches
                config["patch_snapshot"] = {
                    "suite": state["suite_id"],
                    "sha256": patches["sha256"],
                }
                save(folder / "configuration.json", config)
                save(folder / "suite.json", state)
            started = time.monotonic()
            prepare = queue.prepare if queue else prepare_stack
            stack, tracy = prepare(folder, profiles, repos, notify, cancelled, patches)
            if tt:
                provenance["stack_prepare_s"] = time.monotonic() - started
            provenance.update(stack)
            if tt and inspect_sources(source_stack, output)[0] != repos:
                raise ValueError("Sources changed during setup. Start a new run.")
            if provenance["runtime"] == "source":
                record = BUILD_RECORD
                if patches or source_stack == "aligned":
                    record = stack_root(stack) / "build/profile-stack.json"
                if patches:
                    verify_stack(stack_root(stack), stack["patched_trees"])
                save(record, load(folder / "build.json"))
            if cancelled():
                raise KeyboardInterrupt
            if suite:
                provenance["memory_budget_gib"] = scheduler.memory_budget()
                if campaign:
                    save(folder / "suite.json", state)
                    campaign.prepared(provenance, profiles)
                if queue:
                    queue.batches.append(scheduler.Batch(folder, profiles, notify, state, tracy))
                    return None
                code = scheduler.schedule(
                    output,
                    folder,
                    profiles,
                    notify,
                    cancelled,
                    state,
                    suite.get("fail_fast", False),
                    tracy,
                    pause=campaign.pause if campaign else None,
                )
            else:
                code = capture(
                    first, notify, cancelled, run=folder, provenance=provenance, tracy=tracy
                )
        except CAPTURE_ERRORS as exc:
            code = 130 if isinstance(exc, KeyboardInterrupt) else 1
            error = "Capture cancelled" if code == 130 else str(exc)
            notify(Failure(error))
            if suite:
                state["error"] = error
                for entry in state["models"].values():
                    if entry["status"] in ("queued", "running"):
                        entry.update(status="cancelled" if code == 130 else "skipped")
            elif not (folder / "manifest.json").exists():
                record_failure(folder, first, provenance, error, cancelled=code == 130)
                notify(RunStarted(folder))
        return finish_job(
            output,
            folder,
            source_stack,
            provenance,
            notify,
            code,
            state=state if suite else None,
            rerun=rerun,
            missing=missing,
        )


def finish_job(
    output, folder, source_stack, provenance, notify, code, *, state=None, rerun=None, missing=False
):
    try:
        changed = (
            not missing and provenance["repositories"] != inspect_sources(source_stack, output)[0]
        )
        if "patched_trees" in provenance:
            verify_stack(stack_root(provenance), provenance["patched_trees"])
    except (OSError, ValueError):
        changed = True
    if changed:
        notify(Failure("Sources changed during profiling; results may be inconsistent."))
        for path in folder.glob("models/*/manifest.json") if state else [folder / "manifest.json"]:
            if path.is_file():
                save(path, {**load(path), "source_changed": True})
        if code != 130:
            code = 1
    result = Result(rerun or folder, code)
    if state:
        state.update(status=result.status, ended_at=now(), source_changed=changed)
        save(folder / "suite.json", state)
        overall = publish_rerun(rerun, folder, state) if rerun else result.status
        notify(SuiteReport(result.path, overall, result.status if rerun else None))
    return result
