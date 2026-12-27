"""Compact inactive captures in place without changing their IDs or suite history."""

import hashlib
import json
import os
import re
from contextlib import ExitStack
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZIP_DEFLATED, BadZipFile, ZipFile

from .artifacts import READABLE_FORMATS, load, model_path, run_id, save, suite_lock
from .compact import SNAPSHOT, VERSION, read_header
from .cycles import read_kernel_cycles
from .noc import clock_mhz
from .worker_log import read_worker_log, refresh_failure

ACTIVE = {"queued", "running"}


def disk_usage(path):
    """Allocated bytes. Never descend through a directory symlink."""
    total = 0
    for root, dirs, files in os.walk(path):
        for name in dirs + files:
            total += (Path(root) / name).lstat().st_blocks * 512
    return total


def _stamp(path):
    stat = path.lstat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns


def _local(path):
    if path.resolve() != path:
        raise ValueError(f"Cannot archive linked paths: {path}")
    return path


def _store_entry(output, name):
    if not name or name in (".", "..") or Path(name).name != name:
        raise ValueError("Archive takes saved IDs in the selected run store")
    choices = []
    for parent in output.iterdir():
        root = parent / name
        marker = root / ("suite.json" if parent.name == "suites" else "manifest.json")
        if not parent.is_symlink() and marker.is_file():
            _local(marker)
            if (
                parent.name not in ("single", "suites")
                and load(marker).get("experiment") != parent.name
            ):
                continue
            choices.append(root)
    if len(choices) != 1:
        raise ValueError(f"Expected one saved run or suite in this store: {name}")
    return choices[0]


def _captures(root, models, previous_only):
    if root.parent.name != "suites":
        if models or previous_only:
            raise ValueError("--models and --previous-only require a suite")
        yield root
        return
    state = load(_local(root / "suite.json"))
    if state.get("suite_id") != root.name or state.get("version") != 1:
        raise ValueError("Invalid suite identity or version")
    jobs = state["models"]
    if state["status"] in ACTIVE or any(j["status"] in ACTIVE for j in jobs.values()):
        raise ValueError(f"Cannot archive active suite: {root.name}")
    for attempt in _local(root / "reruns").glob("*/suite.json"):
        if load(_local(attempt)).get("status") in ACTIVE:
            raise ValueError(f"Active rerun in suite: {root.name}")
    if not set(models) <= jobs.keys():
        raise ValueError(f"Choose model or variant keys from {root.name}")
    for key, job in jobs.items():
        path = _local(model_path(root, key, job))
        manifest = _local(path / "manifest.json")
        if manifest.is_file() and load(manifest)["status"] in ACTIVE:
            raise ValueError(f"Active suite member: {key}")
        if models and key not in models:
            continue
        if not models or previous_only:
            for old in job.get("previous", []):
                previous = _local(model_path(root, key, old))
                if previous == path:
                    raise ValueError("Invalid previous attempt")
                yield previous
        if not previous_only and manifest.is_file():
            yield path


def _disposable(path, meta):
    # Only files produced by the profiler. Preserve unknown files, source, CPU
    # fixtures, graph metadata, allocations, phase timings and patch snapshots.
    names = [
        "inputs/eager.pt",
        "traces/metal/.logs/profile_log_device.csv",
        "traces/metal.tracy",
        "traces/host.json",
        "traces/cpu.jsonl",
        "reports/noc.json",
        "logs/worker.log",
        "generated/inspector/programs_log.yaml",
        "generated/inspector/mesh_workloads_log.yaml",
        "generated/inspector/kernels.yaml",
        "generated/watcher/kernel_names.txt",
    ]
    if meta["backend"] == "ttsim":
        names.append("inputs/fixture.pt")
    # Legacy captures may still need raw messages to reconstruct tensor metadata.
    if meta["format"] >= 2:
        names.append("traces/messages.csv")
    for folder, regex in (
        ("traces/noc", r"noc_trace_dev\d+.*_ID\d+\.json"),
        ("tensors", r"\d+_(forward|backward)\.pt"),
        ("graphs", r"fb_.*\.ttnn"),
    ):
        directory = _local(path / folder)
        if directory.is_dir():
            names.extend(
                f"{folder}/{p.name}" for p in directory.iterdir() if re.fullmatch(regex, p.name)
            )
    return {name: _stamp(path / name) for name in sorted(names) if _local(path / name).is_file()}


@dataclass(frozen=True)
class Capture:
    path: Path
    meta: dict
    files: dict
    size: int
    removable: int
    reports: tuple


@dataclass(frozen=True)
class ArchivePlan:
    output: Path
    ids: tuple
    models: tuple
    previous_only: bool
    roots: tuple
    captures: tuple

    @property
    def size(self):
        return sum(c.size for c in self.captures)

    @property
    def removable(self):
        return sum(c.removable for c in self.captures)


def plan_archive(output, ids, *, models=(), previous_only=False):
    """Read-only preflight, shared by the CLI dry run and desktop confirmation."""
    output = Path(output).resolve()
    ids, models = tuple(dict.fromkeys(ids)), tuple(models)
    # A copied capture ID identifies exactly one attempt, unlike --models
    # which follows the current attempt every time the command is issued.
    if len(ids) == 1 and ":" in ids[0]:
        if models or previous_only:
            raise ValueError("Use a suite ID with --models or --previous-only")
        suite, _, member = ids[0].partition(":")
        root = _store_entry(output, suite)
        key, _, _ = member.partition("@")
        if root.parent.name != "suites" or not key:
            raise ValueError("Expected a suite capture ID")
        paths = [p for p in _captures(root, (), False) if run_id(p) == ids[0]]
        if len(paths) != 1:
            raise ValueError(f"Unknown capture: {ids[0]}")
        roots = (root,)
        targets = [paths]
    else:
        if not ids or (models and len(ids) != 1):
            raise ValueError("Select saved IDs; use --models with exactly one suite")
        roots = tuple(_store_entry(output, key) for key in ids)
        targets = [_captures(root, models, previous_only) for root in roots]
    captures = []
    for paths in targets:
        for path in dict.fromkeys(paths):
            meta = load(_local(path / "manifest.json"))
            if meta.get("format") not in READABLE_FORMATS or meta.get("backend") not in (
                "cpu",
                "ttsim",
            ):
                raise ValueError(f"Unsupported capture: {path}")
            if meta.get("run_id", run_id(path)) != run_id(path):
                raise ValueError(f"Run identity changed: {path}")
            if meta.get("status") not in ("completed", "failed", "cancelled"):
                raise ValueError(f"Cannot archive active capture: {path}")
            archived = meta.get("archive")
            if archived:
                if archived.get("version") != VERSION or archived.get("state") not in (
                    "cleaning",
                    "complete",
                ):
                    raise ValueError("Unsupported archive state")
                if not _local(path / SNAPSHOT).is_file():
                    raise ValueError(f"Missing measurement archive: {path}")
                if archived["state"] == "complete":
                    continue
            reports = []
            for name in ("events", "associations"):
                report = _local(path / f"reports/{name}.json")
                if not report.is_file():
                    raise ValueError(f"Missing results: {report}")
                reports.append(_stamp(report))
            checks = _local(path / "reports/comparison.json")
            if (checks.exists() or meta.get("numeric_pass") is not None) and (
                not checks.is_file() or not isinstance(load(checks), dict)
            ):
                raise ValueError(f"Missing numerical checks: {path}")
            if checks.exists():
                reports.append(_stamp(checks))
            _local(path / "reports/summary.md")
            target = _local(path / SNAPSHOT)
            files = _disposable(path, meta)
            if target.exists() and not archived:
                # Interrupted between publishing the ZIP and marking the manifest.
                existing = _verify(target)
                if existing.get("id") != run_id(path) or existing.get("originals") != {
                    name: list(stamp) for name, stamp in files.items()
                }:
                    raise ValueError(f"Unclaimed archive: {target}")
            removable = sum((path / n).lstat().st_blocks * 512 for n in files)
            captures.append(Capture(path, meta, files, disk_usage(path), removable, tuple(reports)))
    return ArchivePlan(output, ids, models, previous_only, roots, tuple(captures))


def _digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _verify(path):
    try:
        with ZipFile(path) as archive:
            if archive.testzip() is not None:
                raise ValueError("Corrupt measurement archive")
    except BadZipFile as exc:
        raise ValueError("Corrupt measurement archive") from exc
    return read_header(path)


def _snapshot(capture, target):
    path = capture.path
    cycles = read_kernel_cycles(path, strict=True)
    events = load(path / "reports/events.json")
    for sample in capture.meta.get("benchmark", {}).get("samples", []):
        if not sample.get("timed_calls") or capture.meta["backend"] != "ttsim":
            continue
        timed = sum(
            span is not None and span.duration is not None
            for e in events
            if e["step"] == sample["step"] and sample["phase"] in ("step", e["phase"])
            for span in [cycles.get((e.get("device"), e.get("dispatch_id")))]
        )
        if timed < sample["timed_calls"]:
            raise ValueError(f"Missing device timings: {path}")
    header = {
        "version": VERSION,
        "id": run_id(path),
        "clock_mhz": clock_mhz(path),
        "cycles": [[d, i, s.start, s.end] for (d, i), s in cycles.items()],
        "originals": {name: list(stamp) for name, stamp in capture.files.items()},
    }
    with ZipFile(target, "w", ZIP_DEFLATED, compresslevel=3) as archive:
        archive.writestr("measurements.json", json.dumps(header, allow_nan=False))
        for name in capture.files:
            if name.startswith("traces/noc/"):
                archive.write(path / name, name.removeprefix("traces/"))
            elif name in ("reports/noc.json", "logs/worker.log"):
                archive.write(path / name, name)
    if _verify(target) != header:
        raise ValueError(f"Archive verification failed: {path}")
    return header


def _compact(capture):
    path, meta = capture.path, capture.meta.copy()
    marker, target = path / "manifest.json", path / SNAPSHOT
    if meta.get("archive"):
        info = meta["archive"]
        if _digest(target) != info["sha256"]:
            raise ValueError(f"Archive changed: {path}")
        header = _verify(target)
    else:
        with NamedTemporaryFile(dir=target.parent, delete=False) as stream:
            tmp = Path(stream.name)
        try:
            header = _snapshot(capture, tmp)
            info = {
                "version": VERSION,
                "state": "cleaning",
                "before_bytes": capture.size,
                "sha256": _digest(tmp),
                "created_at": datetime.now(UTC).isoformat(),
            }
            log = read_worker_log(path)
            if log.mock_meshes:
                meta["mock_meshes"] = sorted(log.mock_meshes)
            refresh_failure(meta, log)
            if load(marker) != capture.meta or _disposable(path, meta) != capture.files:
                raise ValueError("Capture changed while archiving")
            if target.exists():
                if _verify(target) != header:
                    raise ValueError("Unclaimed measurement archive")
                tmp.replace(target)
            else:
                os.link(tmp, target)
            try:
                save(marker, {**meta, "archive": info})
            except BaseException:
                if not load(marker).get("archive"):
                    target.unlink()
                raise
        finally:
            tmp.unlink(missing_ok=True)
    # Never take deletion paths from the archive or manifest. An interrupted
    # cleanup resumes only for the same files approved during preflight.
    if header["id"] != run_id(path):
        raise ValueError("Archive identity mismatch")
    for name, stamp in capture.files.items():
        file = _local(path / name)
        if header["originals"].get(name) != list(stamp) or _stamp(file) != stamp:
            raise ValueError(f"Capture file changed: {file}")
        file.unlink()
    summary = _local(path / "reports/summary.md")
    if summary.is_file():
        text = summary.read_text()
        text = text.replace(
            "[Worker log](../logs/worker.log)", "[Compressed worker log](measurements.zip)"
        )
        text = text.replace("[NoC traffic](noc.json)", "[Compressed NoC traffic](measurements.zip)")
        if "## Archived capture" not in text:
            text += "\n## Archived capture\n\nRaw profiler logs and result tensors were removed. Open this capture in Trace Explorer to compare saved results.\n"
        with NamedTemporaryFile(mode="w", dir=summary.parent, delete=False) as stream:
            stream.write(text)
        Path(stream.name).replace(summary)
    info.update(state="complete", after_bytes=disk_usage(path))
    save(marker, {**meta, "archive": info})
    return capture.size - disk_usage(path)


def archive_runs(plan, progress=None):
    """Validate all targets under locks before starting any irreversible work."""
    with ExitStack() as stack:
        for root in sorted(plan.roots):
            stack.enter_context(suite_lock(_local(root)))
        current = plan_archive(
            plan.output, plan.ids, models=plan.models, previous_only=plan.previous_only
        )
        if current != plan:
            raise ValueError("Selection changed since preview; refresh and try again")
        for capture in plan.captures:
            rows = load(capture.path / "reports/events.json")
            links = load(capture.path / "reports/associations.json")
            if (
                not isinstance(rows, list)
                or not isinstance(links, list)
                or len(rows) != capture.meta.get("events", len(rows))
            ):
                raise ValueError(f"Missing or invalid results: {capture.path}")
        saved = 0
        for i, capture in enumerate(plan.captures, 1):
            if progress:
                progress(i, len(plan.captures), run_id(capture.path))
            saved += _compact(capture)
        return saved
