"""Read the profiling catalogue without opening traces or importing PyTorch."""

from contextlib import ExitStack
from dataclasses import dataclass
from datetime import datetime
from functools import cached_property
from pathlib import Path

from tt_trace.artifacts import (
    READABLE_FORMATS,
    load,
    model_path,
    profile_key,
    save,
    sort_key,
    suite_lock,
)
from tt_trace.benchmarks import METRICS, compare_metric, metric, xla_mode_label
from tt_trace.layout import read_stores
from tt_trace.patches import categories, selection_label

# Keep the saved purpose IDs compatible with frozen profilers and old sidecars.
PURPOSES = {
    "benchmark": "Performance",
    "verification": "Verification",
    "candidate": "Experiments",
    "diagnostic": "Diagnostics",
}
LABELS = {**PURPOSES, "unclassified": "Unclassified"}
ALIASES = {
    "performance": "benchmark",
    "experiment": "candidate",
    "experiments": "candidate",
    "diagnostics": "diagnostic",
}


def purpose_id(value):
    return ALIASES.get(value, value)


def diagnostic(profile):
    return any(profile.get(k) for k in ("probe_relu", "probe_batchnorm", "jit_diagnostics")) or any(
        profile.get("optimizations", profile).get(k)
        for k in ("compiler_perf_metrics", "optimizer_decision_trace")
    )


def suggested_purpose(profiles, *, experimental=False, patched=False, tier=None):
    """Accept preset rows or resolved profile dictionaries."""
    if any(diagnostic(row) for row in profiles):
        return "diagnostic"
    if experimental:
        return "candidate"
    if tier:
        return "benchmark"
    if patched:
        return "candidate"
    if not profiles or any(row.get("backend") != "ttsim" for row in profiles):
        return "diagnostic"
    if all(row.get("device_timing", row.get("noc", False)) for row in profiles):
        return "benchmark"
    return "verification"


@dataclass
class Entry:
    path: Path
    meta: dict
    models: dict

    @cached_property
    def tier(self):
        info = self.meta.get("provenance", {})
        if info.get("tier"):
            return info["tier"]
        campaign = info.get("campaign_id")
        if (
            isinstance(campaign, str)
            and campaign
            and Path(campaign).name == campaign
            and campaign != ".."
        ):
            file = self.path.parent.parent / "campaigns" / campaign / "campaign.json"
            if file.is_file() and file.resolve() == file:
                try:
                    state = load(file)
                    if state.get("id") == campaign:
                        return state.get("tier")
                except (OSError, ValueError, AttributeError):
                    pass
        return None

    @cached_property
    def override(self):
        marker = self.path / "history-purpose.json"
        if marker.is_file() and not marker.is_symlink():
            try:
                value = purpose_id(load(marker))
                if value in LABELS:
                    return value
            except (OSError, ValueError, TypeError):
                pass
        return None

    @cached_property
    def classification(self):
        """Return the effective category and the reason for the migration preview."""
        if self.override:
            return self.override, "manual override"
        info = self.meta.get("provenance", {})
        recorded = purpose_id(info.get("purpose"))
        if recorded in LABELS:
            return recorded, "recorded purpose"
        profiles = [m for path, m in self.models.values() if path]
        if any(diagnostic(m) for m in profiles):
            return "diagnostic", "instrumented probe"
        if (
            self.path.parent.parent.name == "experiments"
            or "candidate" in categories(info).values()
        ):
            return "candidate", "experimental store or candidate patch"
        if self.tier in ("focus", "tune", "full"):
            return "benchmark", f"{self.tier} tier"
        if info.get("performance_patches"):
            return "candidate", "optional patch trial"
        if "verification" in self.title.lower():
            return "verification", "verification label"
        if profiles and all(
            m.get("backend") == "ttsim" and m.get("device_timing") is False and not m.get("noc")
            for m in profiles
        ):
            return "verification", "untimed simulator check"
        if info.get("campaign_id"):
            return "diagnostic", "custom campaign"
        return "unclassified", "insufficient evidence"

    @property
    def purpose(self):
        return self.classification[0]

    @property
    def label(self):
        return LABELS[self.purpose]

    @property
    def scope(self):
        return "experiments" if self.purpose == "candidate" else self.purpose

    @property
    def suite(self):
        return "suite_id" in self.meta

    @property
    def title(self):
        if self.meta.get("name"):
            return self.meta["name"]
        if self.suite:
            return f"Suite · {len(self.models)} models"
        return self.meta.get("profile", {}).get("name") or self.meta["experiment"]

    @property
    def description(self):
        return self.meta.get("description", self.meta.get("profile", {}).get("description")) or ""

    @property
    def patch_label(self):
        patches = self.meta.get("provenance", {}).get("performance_patches")
        if not patches:
            return ""
        kinds = categories(self.meta["provenance"])
        return selection_label(kinds) + " · " + patches["sha256"][:12]

    @property
    def active(self):
        return any(
            m.get("status") in ("running", "queued")
            for m in (
                self.meta,
                *self.meta.get("models", {}).values(),
                *(m for _, m in self.models.values()),
            )
        )

    @property
    def date(self):
        try:
            stamp = self.meta.get("provenance", {}).get("started_at")
            value = (
                datetime.fromisoformat(stamp)
                if stamp
                else datetime.strptime(sort_key(self.path)[:16], "%Y%m%dT%H%M%S%z")
            )
            return value.astimezone().strftime("%Y-%m-%d  %H:%M:%S")
        except (ValueError, TypeError):
            return self.path.name

    def provenance(self, name):
        return self.models[name][1].get("provenance") or self.meta.get("provenance", {})

    def previous(self, name):
        return self.meta.get("models", {}).get(name, {}).get("previous", [])

    @cached_property
    def storage(self):
        """Count current and previous captures without opening trace data."""
        records = [m.get("archive") for path, m in self.models.values() if path]
        for name in self.models:
            for attempt in self.previous(name):
                file = model_path(self.path, name, attempt) / "manifest.json"
                if file.is_file() and file.resolve() == file:
                    try:
                        records.append(load(file).get("archive"))
                    except (OSError, ValueError, AttributeError):
                        records.append(None)
        archived = [r for r in records if r]
        if any(r.get("state") == "cleaning" for r in archived):
            return "Cleanup pending"
        if not archived:
            return "Full"
        return "Archived" if len(archived) == len(records) else "Part archived"

    def attempt(self, name):
        if self.models[name][0]:
            return self.provenance(name).get("attempt", len(self.previous(name)) + 1)
        return None

    @property
    def dirty(self):
        return any(self.provenance(name).get("dirty") for name in self.models)

    @property
    def revisions(self):
        """Only show a shared commit when it applies to all current captures."""
        sources = [
            self.provenance(name).get("repositories", {})
            for name, (path, _) in self.models.items()
            if path
        ]
        if not sources:
            return self.meta.get("provenance", {}).get("repositories", {})
        return {
            key: repo
            for key, repo in sources[0].items()
            if all(other.get(key) == repo for other in sources[1:])
        }

    @property
    def status(self):
        if self.meta.get("source_changed"):
            return "Source changed"
        if self.meta.get("cancelled"):
            return "Cancelled"
        status = self.meta.get("status", "unknown")
        if status == "completed" and self.meta.get("numeric_pass") is False:
            status = "mismatch"
        return status.capitalize()

    def matches(self, query, kind, dirty):
        if kind in ("archived", "full"):
            if self.storage == ("Full" if kind == "archived" else "Archived"):
                return False
            kind = ""
        if kind and kind != ("suite" if self.suite else "single"):
            return False
        if dirty and not self.dirty:
            return False
        text = " ".join(
            [
                self.title,
                self.path.name,
                self.status,
                self.storage,
                *self.models,
                *(
                    f"{name} {info.get('branch')} {info.get('commit')} {info.get('subject')}"
                    for model in self.models
                    for name, info in self.provenance(model).get("repositories", {}).items()
                ),
                *(str(meta.get("backend", "")) for _, meta in self.models.values()),
                *(
                    f"{m.get('frontend', '')} {m.get('execution', '')} {m.get('stack', '')}"
                    f" {xla_mode_label(m) or ''}"
                    for _, m in self.models.values()
                ),
                self.description,
                self.patch_label,
                self.purpose,
                self.label,
                self.meta.get("provenance", {}).get("investigation") or "",
            ]
        ).casefold()
        return all(word in text for word in query.casefold().split())


def read_entry(path):
    # Keep aliases distinguishable from their targets for run management.
    path = path.absolute()
    if (path / "suite.json").is_file():
        suite = load(path / "suite.json")
        if suite.get("version") != 1:
            raise ValueError("Unsupported suite version")
        models = {}
        for name, job in suite["models"].items():
            run = model_path(path, name, job)
            if (run / "manifest.json").is_file():
                meta = load(run / "manifest.json")
                original_changed = suite.get("original_source_changed", suite.get("source_changed"))
                if original_changed and "rerun_id" not in job:
                    meta["source_changed"] = True
                models[name] = (run, meta)
            else:
                models[name] = (None, {"experiment": name, **job})
        return Entry(path, suite, models)
    meta = load(path / "manifest.json")
    if meta.get("format") not in READABLE_FORMATS:
        raise ValueError("Unsupported run format")
    return Entry(path, meta, {profile_key(meta): (path, meta)})


def catalogue(output, *, linked=True):
    paths = []
    for store in read_stores(output) if linked else (output.resolve(),):
        paths.extend(p.parent for p in store.glob("*/*/manifest.json"))
        paths.extend(p.parent for p in store.glob("suites/*/suite.json"))
    for folder in sorted(paths, key=sort_key, reverse=True):
        try:
            yield read_entry(folder)
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            continue


def classify_many(output, changes):
    """Validate every selected entry under its suite lock before replacing sidecars."""
    stores = read_stores(output)
    with ExitStack() as locks:
        pending = []
        for entry, purpose in sorted(changes, key=lambda pair: pair[0].path):
            path = entry.path
            store = path.parent.parent
            purpose = purpose_id(purpose)
            if (
                store not in stores
                or path.resolve() != path
                or (purpose is not None and purpose not in LABELS)
            ):
                raise ValueError(f"Invalid classification or capture path: {path}")
            parents = ("suites",) if entry.suite else ("single", entry.meta["experiment"])
            if path.parent.name not in parents:
                raise ValueError(f"Invalid capture location: {path}")
            locks.enter_context(suite_lock(path))
            marker = path / "history-purpose.json"
            source = path / ("suite.json" if entry.suite else "manifest.json")
            if (
                source.is_symlink()
                or marker.is_symlink()
                or (marker.exists() and not marker.is_file())
            ):
                raise ValueError(f"Linked or invalid history metadata: {path}")
            current = read_entry(path)
            if (
                entry.active
                or current.active
                or current.meta != entry.meta
                or current.override != entry.override
            ):
                raise ValueError(f"Active or changed capture: {path}. Refresh and try again.")
            pending.append((marker, purpose))
        for marker, purpose in pending:
            if purpose is None:
                marker.unlink(missing_ok=True)
            else:
                save(marker, purpose)


def migration(entries):
    """Suggest sidecars for confidently classified legacy entries only."""
    for entry in entries:
        if (
            entry.active
            or entry.purpose == "unclassified"
            or entry.meta.get("provenance", {}).get("purpose")
            or (entry.path / "history-purpose.json").exists()
            or (entry.path / "history-purpose.json").is_symlink()
        ):
            continue
        yield entry, entry.purpose


def capture_change(entry, baseline, name, phase, key, threshold, *, comparable=None):
    """Use the same eligibility for manual comparisons in the table and exports."""
    from .trends import series

    before = baseline.models.get(name, (None, {}))[1] if baseline else {}
    result = compare_metric(before, entry.models[name][1], phase, key, threshold)
    if not before:
        result["warnings"] = ["No matching baseline"] if baseline else []
    elif entry.purpose == "benchmark":
        if comparable is None:
            point = series([entry], name, phase, key, baseline=baseline)[0]
            comparable = point.baseline_value is not None
        if not comparable:
            result.update(delta=None, change_pct=None, regression=None)
            result["warnings"].append("ineligible or incompatible performance baseline")
    return result


def history_rows(entries, baseline=None, threshold=5, *, grouped=True):
    from .trends import identity, series

    groups = {}
    for name in {name for entry in entries for name in entry.models}:
        identities = {e.path: identity(e, name) for e in entries if name in e.models}
        for phase in ("step", "forward", "backward"):
            for key in METRICS:
                for point in series(
                    entries, name, phase, key, grouped, identities=identities, baseline=baseline
                ):
                    fields = point.fields()
                    for member in point.entries:
                        groups[member.path, name, phase, key] = fields
    for entry in entries:
        for name, (_, meta) in entry.models.items():
            before = baseline.models.get(name, (None, {}))[1] if baseline else {}
            provenance = entry.provenance(name)
            patches = provenance.get("performance_patches", {})
            for phase in ("step", "forward", "backward"):
                for key, (_, unit) in METRICS.items():
                    stats = metric(meta, phase, key)
                    fields = groups[entry.path, name, phase, key]
                    comparison = capture_change(
                        entry,
                        baseline,
                        name,
                        phase,
                        key,
                        threshold,
                        comparable=fields["history_baseline_median"] is not None,
                    )
                    yield {
                        "run": entry.path.name,
                        "store": entry.path.parent.parent.name,
                        "purpose": entry.purpose,
                        "category": entry.label,
                        "classification": entry.classification[1],
                        "tier": entry.tier,
                        "workspace": provenance.get("workspace"),
                        "investigation": provenance.get("investigation"),
                        "source_branch": provenance.get("source_branch"),
                        "optimizations": meta.get("optimizations", {}),
                        **fields,
                        "run_id": meta.get("run_id"),
                        "attempt": entry.attempt(name),
                        "started_at": provenance.get("started_at"),
                        "date": entry.date,
                        "model": name,
                        "experiment": meta.get("experiment", name),
                        "variant": meta.get("variant"),
                        "phase": phase,
                        "metric": key,
                        "unit": unit,
                        "status": meta.get("status"),
                        "archived": bool(meta.get("archive")),
                        "source_changed": meta.get("source_changed", False),
                        "cancelled": meta.get("cancelled", False),
                        "numeric_pass": meta.get("numeric_pass"),
                        "training_quality": meta.get("training_quality"),
                        "tt_mode": meta.get("tt_mode"),
                        "dirty": provenance.get("dirty"),
                        "commits": {
                            k: v["commit"] for k, v in provenance.get("repositories", {}).items()
                        },
                        "build_id": provenance.get("build_id"),
                        "snapshot_id": provenance.get("isolation", {}).get("snapshot_id"),
                        "image": provenance.get("image"),
                        "performance_patches": patches.get("sets", []),
                        "patch_categories": categories(provenance),
                        "performance_patch_sha256": patches.get("sha256"),
                        "fixture_sha256": meta.get("fixture_sha256"),
                        "workers": provenance.get("workers"),
                        "peak_host_rss_bytes": meta.get("peak_host_rss_bytes"),
                        "device_timing": meta.get("device_timing", bool(meta.get("noc"))),
                        "noc": meta.get("noc"),
                        "baseline_id": before.get("run_id"),
                        "threshold_pct": threshold,
                        "min": stats.get("min"),
                        "max": stats.get("max"),
                        "covered": stats.get("covered"),
                        "steps": stats.get("steps"),
                        "fallbacks": meta.get("fallbacks"),
                        **comparison,
                    }
