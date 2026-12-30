"""Read-only storage review, including attempts outside the archive selection."""

from collections import defaultdict
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from .archive import disk_usage, plan_archive
from .artifacts import WORKSPACE, load, model_path, run_id
from .history import catalogue
from .ranking import failures
from .retention import CONTROL, protection_reasons, recommendations, signature, started_at


def _attempts(entry):
    for name, (path, meta) in entry.models.items():
        job = entry.meta.get("models", {}).get(name, {})
        if path:
            yield name, path, meta, job, False
        for previous in entry.previous(name):
            old = model_path(entry.path, name, previous)
            marker = old / "manifest.json"
            if marker.is_file() and marker.resolve() == marker:
                yield name, old, load(marker), previous, True


def _matches(entries, now):
    """Index complete, passing current captures. A match never authorises archival."""
    newest = {}
    for entry in entries:
        if (
            entry.active
            or entry.dirty
            or entry.meta.get("source_changed")
            or entry.meta.get("mixed_revisions")
        ):
            continue
        for name, (path, meta) in entry.models.items():
            info = entry.provenance(name)
            started = started_at(info)
            if (
                not path
                or path.resolve() != path
                or meta.get("archive")
                or meta.get("run_id") != run_id(path)
                or failures(meta)
                or not info.get("build_id")
                or not meta.get("eager_sha256")
                or not started
                or started > now
            ):
                continue
            key = signature(meta, info, name)
            candidate = (started, meta["run_id"])
            newest[key] = max(candidate, newest.get(key, candidate))
    return newest


@dataclass
class _Review:
    now: datetime
    days: int
    protected: dict
    eligible: dict
    newest: dict
    retired: set


def _space(entry, path, identifier, decision, reasons):
    if path.resolve() != path or (path / "manifest.json").is_symlink():
        reasons.add("linked capture")
        return "Unavailable", None, None
    if entry.active:
        return "Keep", None, None
    try:
        plan = plan_archive(entry.path.parent.parent, [identifier])
        if not plan.captures:
            return "Archived", disk_usage(path), 0
        if len(plan.captures) != 1 or plan.captures[0].path != path:
            raise ValueError("capture identity changed")
        return decision, plan.size, plan.removable
    except (OSError, ValueError, KeyError, TypeError) as exc:
        reasons.add(str(exc))
        return "Unavailable", disk_usage(path), None


def _inspect(entry, attempt, review):
    name, path, meta, job, previous = attempt
    identifier = run_id(path)
    info = meta.get("provenance") or entry.meta.get("provenance", {})
    started = started_at(info)
    age = (review.now - started).days if started else None
    status = job.get("status", meta.get("status"))
    reasons = set(review.protected.get(entry.path.name, ()))
    reasons.update(review.protected.get(identifier, ()))
    if CONTROL.search(name):
        reasons.add("control variant")
    if entry.active:
        reasons.add("active run or suite")
    # A manual lead may have incomplete provenance. Never suggest an exception
    # for pins, controls, documented evidence, active work or timing records.
    guarded = bool(reasons)
    if (
        entry.dirty
        or info.get("dirty")
        or entry.meta.get("source_changed")
        or entry.meta.get("mixed_revisions")
    ):
        reasons.add("dirty, changed or mixed sources")
    if entry.purpose == "unclassified":
        reasons.add("unclassified purpose")
    if entry.suite and entry.meta.get("status") != "completed":
        reasons.add(f"suite {entry.meta.get('status', 'unknown')}")
    if age is None or age < 0:
        reasons.add("unknown or invalid age")
    elif age < review.days:
        reasons.add(f"younger than {review.days} days")
    if not info.get("build_id") or not meta.get("eager_sha256"):
        reasons.add("missing build or CPU identity")
    issues = failures(meta)
    reasons.update(issues)
    notes = []
    sets = set((info.get("performance_patches") or {}).get("sets", []))
    if sets & review.retired:
        notes.append("retired patch: " + ", ".join(sorted(sets & review.retired)))
    inspect = False
    if previous:
        notes.append("previous attempt")
        current = entry.models[name][1]
        if current.get("run_id") and current.get("status") == "completed":
            notes.append(f"replacement {current['run_id']} (check tensors and settings)")
            inspect = status == "cancelled" and not current.get("archive") and not failures(current)
    if status == "cancelled" or meta.get("cancelled"):
        notes.append("cancelled attempt" if previous else "cancelled; check for abandoned work")
    if (
        entry.suite
        and entry.meta.get("status") == "cancelled"
        and status == "passed"
        and not issues
    ):
        notes.append("passed in a cancelled suite; confirm the trial was abandoned")
        inspect = all(
            j.get("status") in ("passed", "cancelled") for j in entry.meta["models"].values()
        )
    if started and info.get("build_id") and meta.get("eager_sha256"):
        match = review.newest.get(signature(meta, info, name))
        if match and match[0] > started:
            notes.append(f"newer passing match {match[1]}")

    decision = "Keep"
    if identifier in review.eligible and not previous:
        decision = "Eligible"
        notes.append(review.eligible[identifier])
    elif inspect and not guarded:
        decision = "Inspect"
    decision, size, removable = _space(entry, path, identifier, decision, reasons)
    if decision == "Keep" and not reasons:
        reasons.add("previous attempt" if previous else "incomplete timing or suite checks")

    peak = meta.get("peak_host_rss_bytes")
    reservation = info.get("reservation_gib")
    return {
        "id": identifier,
        "category": entry.label,
        "status": status,
        "previous": previous,
        "age_days": age,
        "decision": decision,
        "reasons": sorted(reasons),
        "notes": notes,
        "size_bytes": size,
        "removable_bytes": removable,
        "peak_host_rss_bytes": peak,
        "reservation_gib": reservation,
        "rss_overrun": peak > reservation * 2**30 if peak and reservation else None,
    }


def cleanup_report(output, days=7, keep=(), *, cancelled=lambda: False):
    """Account for individual captures; only eligible bytes count toward the preview."""
    output = Path(output).resolve()
    entries = list(catalogue(output))
    protected = protection_reasons(output, entries, keep)
    eligible = {key: reason for key, _, reason in recommendations(output, entries, protected, days)}
    local = [entry for entry in entries if entry.path.parent.parent == output]
    now = datetime.now(UTC)
    retired = {p.name for p in (WORKSPACE / "patches/archive").glob("*/*") if p.is_dir()}
    review = _Review(now, days, protected, eligible, _matches(local, now), retired)
    rows = []
    totals = defaultdict(
        lambda: {"captures": 0, "size_bytes": 0, "unknown_sizes": 0, "removable_bytes": 0}
    )
    seen = set()
    for entry in local:
        for attempt in _attempts(entry):
            if cancelled():
                raise InterruptedError("Review cancelled")
            if attempt[1] in seen:
                continue
            seen.add(attempt[1])
            row = _inspect(entry, attempt, review)
            rows.append(row)
            total = totals[row["decision"]]
            total["captures"] += 1
            total["size_bytes"] += row["size_bytes"] or 0
            total["unknown_sizes"] += row["size_bytes"] is None
            total["removable_bytes"] += row["removable_bytes"] or 0
    rows.sort(key=lambda row: (-(row["size_bytes"] or 0), row["id"]))
    return {
        "store": str(output),
        "days": days,
        "totals": dict(totals),
        "captures": rows,
        "rss_overruns": sum(r["rss_overrun"] is True for r in rows),
        "rss_unknown": sum(r["rss_overrun"] is None for r in rows),
    }
