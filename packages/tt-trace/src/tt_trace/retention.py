"""Read-only retirement suggestions. Archive execution requires separate consent."""

import os
import re
from collections import defaultdict
from datetime import UTC, datetime, timedelta
from pathlib import Path

from .artifacts import WORKSPACE, load, model_path, run_id
from .benchmarks import compare_metric, metric
from .campaigns import campaigns, protected_suites
from .history import catalogue, purpose_id
from .layout import read_stores
from .leaderboard import pins
from .patches import ALIGNED_PROMOTED, patch_id
from .ranking import capture_meta, failures, fingerprint, workload

CONTROL = re.compile(r"(^|[-_ ])(baseline|reference|control)s?([-_ ]|$)", re.IGNORECASE)


def protection_reasons(output, entries, keep):
    """Protect references in either store, including published patch evidence."""
    protected = defaultdict(set)
    for ref in keep:
        protected[ref].add("explicitly kept")
    for store in read_stores(output):
        for ref in protected_suites(store):
            protected[ref].add("unfinished campaign")
        for group in pins(store).values():
            for ref in group.values():
                protected[ref].add("leaderboard pin")
        for state in campaigns(store):
            for stage in state["stages"]:
                if stage.get("suite") and (state.get("tier") or CONTROL.search(stage["id"])):
                    protected[stage["suite"]].add(
                        "benchmark tier" if state.get("tier") else "campaign control"
                    )
    # Linux QSettings NativeFormat. The standalone CLI has no Qt dependency.
    config = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config")
    settings = config / "TT Workbench/Trace Explorer.conf"
    if settings.is_file():
        for line in settings.read_text(errors="replace").splitlines():
            if line.startswith("baseline="):
                protected[line.split("=", 1)[1].strip().strip('"')].add("Explorer baseline")
    evidence = set()
    documents = [*WORKSPACE.glob("*.md")]
    for folder in ("docs", "patches", "benchmarks"):
        documents.extend((WORKSPACE / folder).rglob("*.md"))
    for path in documents:
        if not path.is_symlink():
            evidence.update(re.findall(r"(?<![0-9a-f])[0-9a-f]{8}(?![0-9a-f])", path.read_text()))
    standard = ALIGNED_PROMOTED | {
        patch_id(p.name) for p in (WORKSPACE / "patches/fixes").glob("*/")
    }
    for entry in entries:
        info = entry.meta.get("provenance", {})
        patches = info.get("performance_patches") or {}
        recorded = purpose_id(info.get("purpose"))
        key = entry.path.name
        if entry.purpose == "benchmark" or entry.tier:
            protected[key].add("Performance history")
        if recorded and entry.purpose != recorded:
            protected[key].add("changed category")
        if CONTROL.search(entry.title) or CONTROL.search(key):
            protected[key].add("control or reference")
        if key.split("_")[-1] in evidence:
            protected[key].add("documented evidence")
        if (info.get("campaign_id") or "").split("_")[-1] in evidence:
            protected[key].add("documented campaign")
        if promoted := standard.intersection(map(patch_id, patches.get("sets", []))):
            protected[key].add("promoted fix: " + ", ".join(sorted(promoted)))
        for ref in (info.get("control"), entry.meta.get("baseline"), entry.meta.get("retry_of")):
            if ref:
                protected[ref].add("referenced control, baseline or retry source")
        config = entry.path / "configuration.json"
        if entry.suite and config.is_file() and config.resolve() == config:
            data = load(config)
            if origin := (data.get("patch_snapshot") or {}).get("suite"):
                protected[origin].add("patch snapshot source")
            for profile in data.get("profiles", []):
                if ref := profile.get("reference"):
                    protected[ref].add("profile reference")
        for name, (_, meta) in entry.models.items():
            for ref in (
                meta.get("reference_id"),
                meta.get("reference"),
                meta.get("profile", {}).get("reference"),
            ):
                if ref:
                    protected[ref].add("capture reference")
            if entry.suite:
                for old in entry.previous(name):
                    if (old.get("rerun_id") or "").split("_")[-1] in evidence:
                        protected[key].add("documented previous attempt")
            if (meta.get("provenance", {}).get("rerun_id") or "").split("_")[-1] in evidence:
                protected[key].add("documented rerun")
    # Pins can be paths, suite IDs, or IDs of individual members and attempts.
    for ref in tuple(protected):
        if isinstance(ref, str):
            for part in (Path(ref).name.split(":")[0], *Path(ref).parts):
                protected[part].update(protected[ref])
    return protected


def review(output, days=7, keep=()):
    """Suggest individual current captures, never previous attempts or failed suites."""
    output = Path(output).resolve()
    entries = list(catalogue(output))
    protected = protection_reasons(output, entries, keep)
    yield from recommendations(output, entries, protected, days)


def signature(meta, info, name):
    return fingerprint(
        [
            workload(meta),
            name,
            info["build_id"],
            info.get("performance_patches"),
            meta.get("optimizations"),
            meta["eager_sha256"],
            meta.get("kernel_cache"),
        ]
    )


def started_at(info):
    try:
        started = datetime.fromisoformat(info["started_at"])
        return started if started.tzinfo else None
    except (KeyError, ValueError, TypeError):
        return None


def recommendations(output, entries, protected, days):
    """Apply the same eligibility gates to the preview and the detailed report."""
    if days < 0:
        raise ValueError("Age must be nonnegative")
    now = datetime.now(UTC)
    cutoff = now - timedelta(days=days)
    candidates = []
    fastest = {}
    newest_timed = {}
    for entry in entries:
        root = entry.path
        if (
            root.parent.parent != output
            or root.resolve() != root
            or root.name in protected
            or entry.active
            or entry.dirty
            or entry.meta.get("status") != "completed"
            or entry.meta.get("source_changed")
            or entry.meta.get("mixed_revisions")
            or entry.purpose not in ("verification", "candidate", "diagnostic")
        ):
            continue
        if entry.suite and any(
            job.get("status") != "passed" for job in entry.meta["models"].values()
        ):
            continue
        for name, (path, meta) in entry.models.items():
            if (
                not path
                or path.resolve() != path
                or meta.get("archive")
                or meta.get("run_id") != run_id(path)
                or CONTROL.search(name)
                or failures(meta)
            ):
                continue
            info = entry.provenance(name)
            if not info.get("build_id") or not meta.get("eager_sha256"):
                continue
            started = started_at(info)
            if not started or started > now:
                continue
            # Only exact repeat checks can supersede untimed verification.
            group = signature(meta, info, name)
            identifier = meta["run_id"]
            if meta.get("device_timing", meta.get("noc")):
                timing = metric(meta, "step", "span_cycles")
                if (
                    not timing.get("median")
                    or not timing.get("steps")
                    or timing.get("covered") != timing["steps"]
                ):
                    continue
                measured = (timing["median"], identifier)
                stamp = (started, identifier)
                fastest[group] = min(measured, fastest.get(group, measured))
                newest_timed[group] = max(stamp, newest_timed.get(group, stamp))
            candidates.append((started, group, entry.purpose, identifier))

    latest = {}
    for _, identifier in fastest.values():
        protected[identifier].add("fastest matching timing")
    for _, identifier in newest_timed.values():
        protected[identifier].add("newest matching timing")
    for started, group, purpose, identifier in sorted(candidates, reverse=True):
        if purpose == "verification":
            newer, winner = latest.setdefault(group, (started, identifier))
            if started >= newer:
                protected[identifier].add("no newer matching verification")
                continue
            reason = f"Verification · newer matching check {winner}"
        else:
            reason = (
                "Experiment · review completed investigation"
                if purpose == "candidate"
                else "Diagnostic · review resolved issue"
            )
        if started > cutoff:
            protected[identifier].add(f"younger than {days} days")
        if identifier not in protected:
            yield identifier, purpose, reason


def superseded(output, days=7, keep=()):
    """Yield (store ID, current suite keys, evidence). Never touch partial attempts."""
    if days < 0:
        raise ValueError("Age must be nonnegative")
    now = datetime.now(UTC)
    cutoff = now - timedelta(days=days)
    output = Path(output).resolve()
    entries = list(catalogue(output))
    protected = set(protection_reasons(output, entries, keep))
    protected.update(e.path.name for e in entries if e.purpose != "unclassified")
    candidates = []
    markers = [*output.glob("*/*/manifest.json"), *output.glob("suites/*/suite.json")]
    for marker in markers:
        root = marker.parent
        if marker.resolve() != marker:
            continue
        state = load(marker)
        suite = marker.name == "suite.json"
        if state.get("baseline"):
            protected.add(state["baseline"])
        if state.get("retry_of"):
            protected.add(state["retry_of"])
        if state.get("status") != "completed" or state.get("source_changed"):
            continue
        if suite:
            if state.get("mixed_revisions") or state.get("suite_id") != root.name:
                continue
            captures = [
                (key, model_path(root, key, job) / "manifest.json")
                for key, job in state["models"].items()
            ]
        else:
            captures = [(None, marker)]
        for key, file in captures:
            if not file.is_file() or file.resolve() != file:
                continue
            meta = capture_meta(file.parent)
            if (
                meta.get("archive")
                or (meta.get("variant") or "").rsplit("--", 1)[-1]
                in ("control", "reference", "baseline")
                or failures(meta)
                or not meta.get("run_id")
                or not metric(meta, "step", "span_cycles").get("median")
            ):
                continue
            try:
                date = datetime.fromisoformat(meta["provenance"]["started_at"])
            except (KeyError, ValueError, TypeError):
                continue
            if date.tzinfo and date <= now:
                candidates.append((date, root.name, key, meta))

    # Newest first: a winner must itself retain its full trace. Do not
    # substitute a patched build for an unpatched baseline or change fidelity.
    retained = []
    groups = {}
    for date, name, key, meta in sorted(candidates, key=lambda c: c[0], reverse=True):
        winner = None
        if date <= cutoff and name not in protected and meta.get("run_id") not in protected:
            for newer, other in retained:
                if newer <= date:
                    continue
                if any(
                    meta.get("optimizations", {}).get(k) != other.get("optimizations", {}).get(k)
                    for k in (
                        "math_fidelity",
                        "fp32_acc",
                        "sdpa_precision",
                        "nhwc_input",
                        "weight_dtype",
                        "aot_autograd",
                        "lazy_execution",
                    )
                ):
                    continue
                if bool(meta["provenance"].get("performance_patches")) != bool(
                    other["provenance"].get("performance_patches")
                ):
                    continue
                diff = compare_metric(meta, other, "step", "span_cycles", 5)
                if (
                    not diff["warnings"]
                    and diff["change_pct"] is not None
                    and diff["change_pct"] <= -5
                ):
                    winner = (
                        f"{meta['run_id']} → {other['run_id']} ({diff['change_pct']:.1f}% span)"
                    )
                    break
        if winner:
            groups.setdefault(name, []).append((key, winner))
        else:
            retained.append((date, meta))
    for name, items in groups.items():
        yield name, tuple(k for k, _ in items if k is not None), [msg for _, msg in items]
