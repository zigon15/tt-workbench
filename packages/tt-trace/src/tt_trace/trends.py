"""Build the same history points for the chart and offline exports."""

from dataclasses import dataclass, field
from math import isfinite
from statistics import median

from tt_trace.benchmarks import metric
from tt_trace.ranking import exclusions, fingerprint, workload


@dataclass
class Point:
    workload_id: str
    series_id: str
    group_id: str
    reasons: list
    revision: str | None
    entries: list = field(default_factory=list)
    values: list = field(default_factory=list)
    previous_revision: str | None = None
    previous_group: str | None = None
    previous_value: float | None = None
    baseline_value: float | None = None

    @property
    def value(self):
        return median(self.values) if self.values else None

    def change(self, reference):
        if self.reasons or not reference or self.value is None:
            return None
        return 100 * (self.value - reference) / reference

    def fields(self):
        return {
            "history_workload": self.workload_id,
            "series_id": self.series_id,
            "group_id": self.group_id,
            "group_members": [e.path.name for e in self.entries],
            "group_count": len(self.entries),
            "group_start": self.entries[0].date,
            "group_end": self.entries[-1].date,
            "group_median": self.value if not self.reasons else None,
            "group_min": min(self.values, default=None) if not self.reasons else None,
            "group_max": max(self.values, default=None) if not self.reasons else None,
            "previous_revision": self.previous_revision,
            "previous_group": self.previous_group,
            "previous_median": self.previous_value,
            "previous_change_pct": self.change(self.previous_value),
            "history_baseline_median": self.baseline_value,
            "history_baseline_change_pct": self.change(self.baseline_value),
            "excluded": self.reasons,
        }


def history_workload(meta):
    """Choose a plot for one model, input, execution mode and precision."""
    fields = {
        k: meta.get(k)
        for k in (
            "experiment",
            "backend",
            "size",
            "batch_size",
            "input_shape",
            "backward",
            "frontend",
            "stack",
            "execution",
            "precision",
            "tt_mode",
        )
    }
    fields["optimization_level"] = meta.get("optimizations", {}).get("optimization_level", 0)
    return fingerprint(fields)


def identity(entry, model):
    """Keep distinct builds and revisions separate even when the medians match."""
    meta = entry.models[model][1]
    info = entry.provenance(model)
    data = {**meta, "provenance": info}
    suite = entry.meta if entry.suite else None
    reasons = exclusions(data, suite, suite["models"][model] if suite else None)
    revision = info.get("repositories", {}).get("workbench", {})
    if not revision.get("commit") or info.get("dirty") or revision.get("dirty"):
        reasons.append("missing or dirty Workbench revision")
    # Compare revisions of the compiler, but never pool different builds.
    settings = workload(data)
    sources = settings.pop("stack")
    config = fingerprint(
        [
            history_workload(data),
            settings,
            model,
            meta.get("optimizations"),
            meta.get("kernel_cache"),
            info.get("performance_patches"),
            entry.purpose,
            entry.tier,
        ]
    )
    return config, revision.get("commit"), fingerprint([info.get("build_id"), sources]), reasons


def series(entries, model, phase, key, grouped=True, *, identities=None, baseline=None):
    """A pinned capture is a fixed reference even when filtered out of the plot."""
    points = {}
    pinned = None
    if baseline and model in baseline.models:
        pinned = series([baseline], model, phase, key, False)[0]
    members = [e for e in entries if model in e.models]
    for entry in sorted(
        members, key=lambda e: (e.provenance(model).get("started_at") or e.date, e.path.name)
    ):
        meta = entry.models[model][1]
        if identities is None:
            config, commit, build, reasons = identity(entry, model)
        else:
            config, commit, build, excluded = identities[entry.path]
            reasons = excluded.copy()
        stats = metric(meta, phase, key)
        sample = stats.get("median")
        if not isinstance(sample, (int, float)) or not isfinite(sample):
            sample = None
        if sample is None or not stats.get("steps") or stats.get("covered") != stats["steps"]:
            reasons.append("missing or partial measurement")
        if key == "host_ns" and entry.provenance(model).get("workers", 1) > 1:
            reasons.append("concurrent host timing")
        unique = (
            [entry.path.parent.parent.name, entry.path.name] if reasons or not grouped else None
        )
        group = fingerprint([config, commit, build, phase, key, unique])
        point = points.setdefault(
            group, Point(history_workload(meta), config, group, reasons, commit)
        )
        point.entries.append(entry)
        if sample is not None:
            point.values.append(sample)
    # Repeated runs of a revision are never their own previous commit.
    # Remember the previous two distinct revisions per compatible series.
    recent = {}
    for point in points.values():
        if point.reasons:
            continue
        if pinned and not pinned.reasons and pinned.series_id == point.series_id:
            point.baseline_value = pinned.value
        last, earlier = recent.get(point.series_id, (None, None))
        previous = earlier if last and last.revision == point.revision else last
        if previous:
            point.previous_revision = previous.revision
            point.previous_group = previous.group_id
            point.previous_value = previous.value
        recent[point.series_id] = point, previous
    return list(points.values())
