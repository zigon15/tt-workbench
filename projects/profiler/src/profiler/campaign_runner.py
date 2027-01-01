"""One local coordinator per campaign. Suite manifests own the per-capture journal."""

import json
import shutil
import threading
import time
from collections import Counter
from contextlib import nullcontext
from dataclasses import asdict, replace
from functools import partial
from pathlib import Path
from statistics import median

from tt_trace.artifacts import (
    append,
    load,
    model_path,
    profile_key,
    run_id,
    save,
    suite_lock,
    validate_variant,
)
from tt_trace.campaigns import configuration, read_campaign
from tt_trace.checks import cosine_summary, read_checks
from tt_trace.compilation import row as compilation_row
from tt_trace.ranking import candidates, fingerprint, winners
from tt_trace.reports import bundle
from tt_trace.retention import superseded

from . import capture, resources, scheduler, workspace
from .api import resolve_job
from .build import build_lock
from .campaign import checked_suite, identity, materialize
from .events import Cancellation, ModelStatus, Resources, SuiteStarted
from .jobs import SharedQueue, finish_job, now, publish_rerun, run_job
from .patches import read_series
from .provenance import inspect_sources, require_clean
from .sweeps import trial_group


def shortlist_ranks(screen, full):
    """Compare order on the same passing shortlist. Never compare cycles across trace modes."""

    def scores(path):
        return {
            run.name: meta["benchmark"]["summary"]["step"]["span_cycles"]["median"]
            for run, meta, errors in candidates(path)
            if not errors
        }

    first, last = scores(screen), scores(full)
    groups = {}
    for row in load(full / "configuration.json")["profiles"]:
        key = profile_key(row)
        if key in first and key in last:
            groups.setdefault(trial_group(row), []).append(key)
    changes = []
    for keys in groups.values():
        for key in keys:
            a, b = (1 + sum(scores[k] < scores[key] for k in keys) for scores in (first, last))
            changes.append({"key": key, "screen_rank": a, "full_rank": b, "trials": len(keys)})
    return changes


class Paused(RuntimeError):
    pass


def export(folder, destination, stages=None):
    state = read_campaign(folder)
    output = folder.parents[1]
    report = {
        "version": 1,
        "campaign": state,
        "configuration": configuration(folder, state),
        "captures": [],
        "compilation": [],
        "samples": [],
        "checks": [],
        "gradient_steps": [],
        "suites": {},
        "shortlists": [],
        "resources": [],
    }
    selected = {s["id"] for s in stages or state["stages"]}
    events = folder / "events.jsonl"
    if events.is_file() and not events.is_symlink():
        with events.open() as stream:
            for line in stream:
                try:
                    event = json.loads(line)
                except ValueError:
                    continue  # A concurrent checkpoint may have a partial final line.
                if event.get("event") == "resources" and event["stage_id"] in selected:
                    report["resources"].append(
                        {"stage": event["stage_id"], "time": event["time"], **event["sample"]}
                    )
    for stage in stages or state["stages"]:
        if not stage.get("suite"):
            continue
        path = checked_suite(output, stage)
        report["shortlists"].extend(
            {"stage": stage["id"], **row} for row in stage.get("shortlist", [])
        )
        report["suites"][path.name] = load(path / "configuration.json")
        for run, meta, reasons in candidates(path):
            labels = {
                "stage": stage["id"],
                "suite": path.name,
                "key": run.name,
                "run_id": meta.get("run_id"),
            }
            checks = read_checks(run)
            report["captures"].append(
                {**meta, **cosine_summary(meta, checks), **labels, "excluded": reasons}
            )
            report["compilation"].append({**compilation_row(run, meta, reasons), **labels})
            for sample in meta.get("benchmark", {}).get("samples", []):
                report["samples"].append({**labels, **sample})
            for source, target in (("tensors", "checks"), ("gradient_steps", "gradient_steps")):
                report[target].extend({**labels, **row} for row in checks.get(source, []))
    if "tier" in report["configuration"] and stages is None:
        from .tier_report import comparisons

        report["comparisons"] = comparisons(report["configuration"], report["captures"])
    bundle(
        destination,
        report,
        (
            "captures",
            "compilation",
            "samples",
            "checks",
            "gradient_steps",
            "shortlists",
            "resources",
            *(("comparisons",) if "comparisons" in report else ()),
        ),
    )


def estimate_key(meta):
    return tuple(
        meta.get(k)
        for k in (
            "experiment",
            "backend",
            "size",
            "backward",
            "probe_relu",
            "probe_batchnorm",
            "precision",
            "device_timing",
            "noc",
            "warmup_steps",
            "measured_steps",
        )
    ) + (
        meta.get("optimizations", {}).get("const_eval_cpu") is False,
        meta.get("stack") or ("reference" if meta.get("backend") == "ttsim" else None),
        meta.get("frontend", "xla" if meta.get("backend") == "ttsim" else "pytorch"),
        meta.get("execution", "compiled"),
        meta.get("tt_mode"),
    )


def estimate_history(output):
    history = {}
    for meta, job in resources.history(output):
        if job.get("elapsed_s"):
            size = job.get("bytes") or meta.get("archive", {}).get("before_bytes")
            stats = meta.get("compilation", {})
            elapsed = job["elapsed_s"] - stats.get("report_wait_s", 0)
            history.setdefault(estimate_key(meta), []).append(
                (elapsed, size, stats.get("report_s"))
            )
    return history


def estimates(output, profiles, workers, *, budget=None, durations=None, history=None):
    """Median prior elapsed and allocated bytes for matching captures, with coverage."""
    if history is None:
        history = estimate_history(output)
    times, sizes = {}, []
    for p in profiles:
        samples = history.get(
            estimate_key({**vars(p), "measured_steps": p.steps, "warmup_steps": p.warmup}), []
        )
        if samples:
            times[p.key] = median(sample[0] for sample in samples)
            if known := [sample[1] for sample in samples if sample[1]]:
                sizes.append(median(known))
    if budget is None:
        budget = scheduler.memory_budget()
    if durations is not None:
        durations.update(times)
    seconds = None
    if len(times) == len(profiles):
        seconds = scheduler.estimate_seconds(profiles, workers, budget, times)
    return {
        "seconds": seconds,
        "memory_budget_gib": budget,
        "bytes": sum(sizes) if len(sizes) == len(profiles) else None,
        "matched": len(times),
    }


def shared_estimate(output, groups, workers, budget, history, *, async_reports=False):
    """Estimate the combined queue once, including exclusive training at the end."""
    durations = {}
    reports = {}
    for key, profiles in groups.items():
        times = {}
        estimates(output, profiles, workers, budget=budget, durations=times, history=history)
        if len(times) != len(profiles):
            return None
        durations.update({(key, name): value for name, value in times.items()})
        if async_reports:
            for p in profiles:
                samples = history[
                    estimate_key({**vars(p), "measured_steps": p.steps, "warmup_steps": p.warmup})
                ]
                measured = [s[2] for s in samples if len(s) > 2 and s[2] is not None]
                if not measured:
                    return None
                reports[key, p.key] = min(times[p.key], median(measured))
    pending, costs = scheduler.combined_queue(
        [(key, profiles, None) for key, profiles in groups.items()], workers, budget
    )
    return scheduler.estimate_queue(
        pending, costs, workers, budget, durations, report_times=reports
    )


def recover(folder, stage, runner=None):
    """Close an abandoned batch under the suite lock, preserving finished attempts."""
    batch = folder
    if key := stage.get("batch"):
        from tt_trace.campaigns import store_path

        batch = store_path(folder, "reruns", key)
    data = load(batch / "suite.json")
    changed = data["status"] == "running"
    for name, job in data["models"].items():
        if job["status"] not in ("running", "queued", "cancelled", "failed"):
            continue
        path = model_path(batch, name, job) / "manifest.json"
        if path.resolve() != path:
            raise ValueError("Linked capture in interrupted suite")
        meta = load(path) if path.exists() else {}
        if runner and meta.get("execution_sha256") and meta.get("stage") == "report":
            runner.recover_report(path.parent, meta, job)
            save(batch / "suite.json", data)
            changed = True
        elif job.get("report_pending") and meta.get("status") != "completed":
            raise Paused(f"Missing report checkpoint for {name}")
        elif job["status"] in ("running", "queued") or job.get("report_pending"):
            job["status"] = "skipped"
            if meta.get("status") == "completed":
                job["status"] = "passed" if meta.get("numeric_pass") else "mismatch"
                job.pop("report_pending", None)
                job.pop("error", None)
                changed = True
            elif meta:
                save(path, {**meta, "status": "failed", "cancelled": True, "error": "Interrupted"})
                job["status"] = "cancelled"
    if changed:
        statuses = {j["status"] for j in data["models"].values()}
        status = (
            "failed"
            if statuses - {"passed", "mismatch"}
            else ("mismatch" if "mismatch" in statuses else "completed")
        )
        data.update(status=status, ended_at=now())
        save(batch / "suite.json", data)
    if batch != folder:
        prior = load(folder / "suite.json")["models"]
        if not any(job.get("rerun_id") == batch.name for job in prior.values()):
            publish_rerun(folder, batch, data)
        stage.pop("batch", None)
    return load(folder / "suite.json")


class Runner(Cancellation):
    def __init__(self, folder, *, allow_dirty=False, retry=False):
        super().__init__()
        self.folder = folder.resolve()
        self.output = self.folder.parents[1]
        self.allow_dirty = allow_dirty
        self.retry = retry
        self.lock = threading.RLock()

    def __call__(self, model=None):
        return super().__call__(model) or (self.folder / "cancel").exists()

    def checkpoint(self, **changes):
        self.state.update(changes, updated_at=now())
        save(self.folder / "campaign.json", self.state)

    def event(self, event, *, stage=None):
        stage = stage or self.stage
        with self.lock:
            data = {
                k: str(v) if isinstance(v, Path) else v
                for k, v in asdict(event).items()
                if v is not None
            }
            append(
                self.folder / "events.jsonl",
                {"time": now(), "stage_id": stage["id"], "event": event.event, **data},
            )
            if isinstance(event, SuiteStarted):
                stage.update(suite=event.path.name, workers=event.workers)
                stage.setdefault("models", {}).update(
                    {key: {"status": "queued"} for key in event.models}
                )
                if event.rerun_path:
                    stage["batch"] = event.rerun_path.name
            elif isinstance(event, ModelStatus):
                stage.setdefault("models", {})[event.model] = data
            elif isinstance(event, Resources):
                stage["resources"] = event.sample
                self.update_eta(event.sample)
            elif event.model and event.event in ("activity", "progress", "error"):
                stage.setdefault("models", {}).setdefault(event.model, {}).update(data)
            self.checkpoint()

    def pause(self):
        if self.state["status"] == "pausing":
            return True
        if (self.folder / "pause").exists() or shutil.disk_usage(self.output).free < self.spec[
            "min_free_gib"
        ] * 2**30:
            with self.lock:
                if self.state["status"] != "pausing":
                    self.checkpoint(
                        status="pausing",
                        reason="Pause requested"
                        if (self.folder / "pause").exists()
                        else "Low disk space",
                    )
            return True
        return False

    def check(self):
        if self():
            raise KeyboardInterrupt
        if self.pause():
            raise Paused(self.state["reason"])

    def waiting(self):
        self.check()
        if self.state["status"] != "waiting":
            self.checkpoint(status="waiting", reason="Waiting for the TT stack lock")

    def before_start(self, repos):
        self.check()
        stack = self.stage.get(
            "source_stack",
            self.state.get("source_stack", "crank" if "tt-xla" not in repos else True),
        )
        sources = self.state.get("stack_sources", {}).get(stack, self.state["sources"])
        if self.state["status"] == "waiting" and inspect_sources(stack, self.output)[0] != repos:
            raise Paused("Sources changed while waiting for the TT stack")
        if any(sources.get(k) != v for k, v in repos.items()):
            raise Paused("Campaign sources changed")
        if (
            self.stage["patch"]
            and self.build_key() not in self.state.get("builds", {})
            and shutil.disk_usage(self.output).free < self.spec["build_free_gib"] * 2**30
        ):
            raise Paused(
                f"Low disk space: the patched build requires at least {self.spec['build_free_gib']} GiB free"
            )
        self.checkpoint(status="running", reason=None)

    def build_key(self):
        # The same series can build distinct PJRT and Crank binaries in Full.
        stack = self.stage.get("source_stack")
        patch = self.stage["patch"]
        if stack and patch:
            return f"{stack}:{patch}"
        return patch or stack or "stock"

    def prepared(self, info, profiles):
        build = info.get("build_id")
        patch = info.get("performance_patches", {}).get("sha256")
        if patch != self.stage["patch"] or self.stage.get("build_id", build) != build:
            raise ValueError("Patch or build changed")
        key = self.build_key()
        if build and self.state.setdefault("builds", {}).setdefault(key, build) != build:
            raise ValueError("Campaign build changed")
        self.stage["build_id"] = build
        self.profiles = profiles
        self.durations = {}
        # Resolve the actual shortlist and current budget after waiting for the stack.
        self.stage["estimate"] = estimates(
            self.output,
            profiles,
            info["workers"],
            budget=info["memory_budget_gib"],
            durations=self.durations,
        )
        self.stage["estimate"]["as_of"] = now()
        self.checkpoint()

    def update_eta(self, sample):
        """Re-estimate unfinished adaptive captures at the observed concurrency."""
        estimate = self.stage["estimate"]
        unfinished = [
            p
            for p in self.profiles
            if self.stage["models"][p.key]["status"] in ("running", "queued")
        ]
        elapsed = sample["running"]
        remaining = None
        if elapsed and all(p.key in self.durations for p in unfinished):
            running = {key: self.durations[key] - seconds for key, seconds in elapsed.items()}
            if min(running.values()) > 0:
                remaining = scheduler.estimate_seconds(
                    unfinished,
                    sample["peak_workers"],
                    estimate["memory_budget_gib"],
                    self.durations,
                    running=running,
                )
        estimate.update(seconds=remaining, as_of=now())

    def recover_report(self, run, meta, job):
        """Finish a verified worker attempt in place, before rerunning missing models."""
        provenance = meta["provenance"]
        stage = self.stage
        if (
            meta["run_id"] != run_id(run)
            or meta.get("source_changed")
            or meta.get("archive")
            or provenance.get("campaign_id") != self.folder.name
            or provenance.get("campaign_stage") != stage["id"]
            or provenance.get("build_id") != stage.get("build_id")
            or provenance.get("performance_patches", {}).get("sha256") != stage["patch"]
        ):
            raise Paused(f"Recovery identity changed for {run.name}")
        self.check()
        with build_lock(meta["backend"] == "ttsim", self.waiting):
            self.before_start(provenance["repositories"])
            if capture.execution_digest(run, meta) != meta["execution_sha256"]:
                raise Paused(f"Report inputs changed for {run.name}; restore the recorded files")
            meta.update(status="running")
            meta.pop("cancelled", None)
            meta.pop("error", None)
            save(run / "manifest.json", meta)
            self.event(ModelStatus(model=run.name, status="running", run_id=run_id(run)))
            started = time.monotonic()
            try:
                capture.publish_report(
                    run,
                    lambda event: self.event(replace(event, model=run.name)),
                    lambda: self() or self.pause(),
                )
            except KeyboardInterrupt:
                self.check()
                raise
            result = load(run / "manifest.json")
            if result["status"] != "completed":
                raise Paused(f"Unable to recover report for {run.name}: {result.get('error')}")
            result["compilation"].update(report_s=time.monotonic() - started, report_recovered=True)
            save(run / "manifest.json", result)
            job.pop("error", None)
            job.pop("report_pending", None)
            job.pop("elapsed_s", None)
            job.update(
                status="passed" if result["numeric_pass"] else "mismatch",
                compilation=result["compilation"],
                peak_host_rss_bytes=result.get("peak_host_rss_bytes"),
                bytes=scheduler.disk_usage(run),
            )
            self.event(
                ModelStatus(
                    model=run.name,
                    status=job["status"],
                    run_id=run_id(run),
                    compilation=job["compilation"],
                    peak_host_rss_bytes=job["peak_host_rss_bytes"],
                    reservation_gib=provenance.get("reservation_gib"),
                )
            )

    def capture(self, data, existing):
        stage = self.stage
        with suite_lock(existing) if existing else nullcontext():
            if existing:
                owner = load(existing / "suite.json")["provenance"]
                if (
                    owner.get("campaign_id") != self.folder.name
                    or owner.get("campaign_stage") != stage["id"]
                ):
                    raise Paused("Suite does not belong to this campaign stage")
                saved = load(existing / "configuration.json")
                if saved["profiles"] != data["profiles"]:
                    raise Paused("Saved profiles changed")
                state = recover(existing, stage, self)
                repeat = {"skipped", "cancelled"}
                if self.retry:
                    repeat.update({"failed", "mismatch"})
                missing = [
                    p
                    for p in data["profiles"]
                    if state["models"][profile_key(p)]["status"] in repeat
                ]
                if not missing:
                    return existing
                if not state["provenance"].get("runtime"):
                    if any(j.get("run_id") for j in state["models"].values()):
                        raise Paused("Missing patch snapshot")
                    existing = None
                else:
                    data = {**saved, "profiles": missing}
            job = resolve_job(data, self.output)
            result = run_job(
                self.output,
                job.profiles,
                self.event,
                self,
                allow_dirty=self.allow_dirty,
                suite=job.suite,
                rerun=existing,
                campaign=self,
            )
            if batch := stage.get("batch"):
                batch_state = load(result.path / "reruns" / batch / "suite.json")
                if batch_state.get("error") and result.code != 130:
                    raise Paused(batch_state["error"])
            stage.pop("batch", None)
            if result.code == 130:
                raise KeyboardInterrupt
            self.check()
            if any(
                j.get("report_pending") for j in load(result.path / "suite.json")["models"].values()
            ):
                raise Paused("Report pending. Resume to verify saved inputs and finish reporting.")
            return result.path

    def start_stage(self, spec, stage, previous):
        key = stage["id"]
        data = materialize(spec, self.output, previous, record=stage)
        if stage.setdefault("preset_sha256", fingerprint(data)) != fingerprint(data):
            raise Paused("Resolved campaign preset changed")
        if stage["patch"] and read_series(data, self.output)[0]["sha256"] != stage["patch"]:
            raise Paused("Optional patches changed")
        stage.update(status="running", profiles=len(data["profiles"]))
        stage.setdefault("started_at", now())
        save(self.folder / "presets" / f"{key}.json", data)
        self.checkpoint()
        return data

    def shared_stages(self):
        """Prepare independent fixed stages, then admit their captures together."""
        if not self.spec.get("overlap"):
            return set()
        pairs = [
            (spec, stage)
            for spec, stage in zip(self.spec["stages"], self.state["stages"], strict=True)
            if spec.get("shared_queue")
        ]
        # Incomplete attempts have their own suite locks and recovery journals.
        # Use the normal resume path, retaining every completed capture.
        if not pairs or any(stage.get("suite") for _, stage in pairs):
            return set()
        queue = SharedQueue(**self.spec["overlap"])
        with build_lock(True, self.waiting):
            try:
                for spec, stage in pairs:
                    if spec["id"] != stage["id"] or "config" not in spec:
                        raise Paused("Shared campaign stage changed")
                    self.stage = stage
                    self.checkpoint(current=stage["id"])
                    self.check()
                    data = self.start_stage(spec, stage, {})
                    job = resolve_job(data, self.output)
                    result = run_job(
                        self.output,
                        job.profiles,
                        partial(self.event, stage=stage),
                        self,
                        allow_dirty=self.allow_dirty,
                        suite=job.suite,
                        campaign=self,
                        queue=queue,
                    )
                    if result is not None:
                        self.check()
                        raise Paused(
                            load(result.path / "suite.json").get("error") or "Preparation failed"
                        )
                # All builds are ready. Use the most conservative available
                # budget, including any drop during setup.
                budget = min(
                    scheduler.memory_budget(),
                    *(b.state["provenance"]["memory_budget_gib"] for b in queue.batches),
                )
                for batch in queue.batches:
                    batch.state["provenance"]["memory_budget_gib"] = budget
                    save(batch.folder / "suite.json", batch.state)
                groups = {
                    b.state["provenance"]["campaign_stage"]: b.profiles for b in queue.batches
                }
                seconds = shared_estimate(
                    self.output,
                    groups,
                    queue.workers,
                    budget,
                    estimate_history(self.output),
                    async_reports=queue.async_reports,
                )
                self.checkpoint(
                    current="shared", shared_estimate={"seconds": seconds, "as_of": now()}
                )
                scheduler.schedule_batches(self.output, queue.batches, self, pause=self.pause)
                if stats := queue.batches[0].state.get("scheduling"):
                    self.checkpoint(shared_schedule={**stats, "estimated_s": seconds})
            finally:
                for batch in queue.batches:
                    for job_state in batch.state["models"].values():
                        if job_state["status"] == "queued":
                            job_state["status"] = "skipped"
                    finish_job(
                        self.output,
                        batch.folder,
                        batch.profiles[0].source_stack,
                        batch.state["provenance"],
                        batch.notify,
                        scheduler.result_code(batch.state, self),
                        state=batch.state,
                    )
        self.check()
        if any(j.get("report_pending") for b in queue.batches for j in b.state["models"].values()):
            raise Paused("Report pending. Resume to verify saved inputs and finish reporting.")
        return {stage["id"] for _, stage in pairs}

    def execute(self):
        previous = {}
        shared = self.shared_stages()
        for spec, stage in zip(self.spec["stages"], self.state["stages"], strict=True):
            if spec["id"] != stage["id"]:
                raise Paused("Campaign stage changed")
            self.stage = stage
            key = stage["id"]
            validate_variant(key)
            path = checked_suite(self.output, stage) if stage.get("suite") else None
            if stage["status"] == "completed":
                previous[key] = path
                continue
            self.checkpoint(current=key)
            self.check()
            if stage["status"] != "captured":
                if key not in shared:
                    data = self.start_stage(spec, stage, previous)
                    path = self.capture(data, path)
                suite = load(path / "suite.json")
                if key not in shared and not stage.get("shared_queue") and suite.get("scheduling"):
                    stage["schedule"] = {
                        **suite["scheduling"],
                        "estimated_s": stage.get("estimate", {}).get("seconds"),
                    }
                if (
                    suite.get("error")
                    or suite.get("source_changed")
                    or suite.get("mixed_revisions")
                ):
                    raise Paused(suite.get("error") or "Unstable capture sources")
                stage["counts"] = dict(Counter(j["status"] for j in suite["models"].values()))
                if not stage["counts"].get("passed") and self.spec.get("tier") != "full":
                    raise Paused(
                        "No passing variants. Inspect errors and resume with --retry-failed"
                    )
                if "confirm" in spec:
                    stage["shortlist"] = shortlist_ranks(previous[spec["confirm"]], path)
                stage.update(status="captured", identity=identity(path))
                self.checkpoint()
            self.check()
            try:
                preset, ids = winners(path)
            except ValueError as exc:
                stage["selection_error"] = str(exc)
            else:
                stage["winners"] = ids
                save(self.folder / "presets" / f"{key}.best.json", preset)
            self.checkpoint()
            export(self.folder, self.folder / "exports" / f"{key}.zip", [stage])
            stage.update(status="completed", ended_at=now())
            previous[key] = path
            self.checkpoint()
        self.checkpoint(status="completed", current=None, reason=None, ended_at=now())

    def run(self):
        with suite_lock(self.folder):
            self.state = read_campaign(self.folder)
            if self.state["status"] in ("completed", "cancelled"):
                raise ValueError("Campaign is finished")
            self.spec = configuration(self.folder, self.state)
            if (
                self.spec.get("isolation") != workspace.current()
                or self.state.get("isolation") != workspace.current()
            ):
                raise ValueError("Run the campaign in its pinned workspace")
            for name in ("presets", "exports"):
                if (self.folder / name).is_symlink():
                    raise ValueError("Linked campaign output directory")
            self.checkpoint(status="running", reason=None, archive_suggestions=[])
            try:
                sources = self.state["sources"]
                stack = (
                    "crank"
                    if "tt-mlir" in sources and "tt-xla" not in sources
                    else "tt-xla" in sources
                )
                stacks = self.state.get(
                    "stack_sources", {self.state.get("source_stack", stack): sources}
                )
                for name, expected in stacks.items():
                    repos = inspect_sources(name, self.output)[0]
                    require_clean(repos, self.allow_dirty)
                    if expected != repos:
                        raise Paused("Campaign sources changed; restore the original checkout")
                self.execute()
            except KeyboardInterrupt:
                for stage in self.state["stages"]:
                    if stage["status"] in ("running", "queued"):
                        stage["status"] = "cancelled"
                self.checkpoint(status="cancelled", ended_at=now(), reason="Cancelled")
                return 130
            except (OSError, ValueError, RuntimeError, KeyError, TypeError) as exc:
                advice = []
                if "disk space" in str(exc):
                    advice = [name for name, _, _ in superseded(self.output)]
                self.checkpoint(status="paused", reason=str(exc), archive_suggestions=advice)
                return 1
            return 0
