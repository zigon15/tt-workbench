"""Build the same history points for the chart and offline exports."""

from dataclasses import dataclass, field
from statistics import median

from tt_trace.benchmarks import metric
from tt_trace.ranking import exclusions, fingerprint, workload


@dataclass
class Point:
    workload_id: str
    series_id: str
    group_id: str
    reasons: list
    entries: list = field(default_factory=list)
    values: list = field(default_factory=list)

    @property
    def value(self):
        return median(self.values) if self.values else None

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
            "excluded": self.reasons,
        }


def history_workload(meta):
    """Choose a plot for one model, input, execution mode and precision."""
    return fingerprint(
        {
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
    )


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
    config = fingerprint(
        [
            history_workload(data),
            workload(data),
            model,
            meta.get("optimizations"),
            meta.get("kernel_cache"),
            info.get("performance_patches"),
            entry.purpose,
            entry.tier,
        ]
    )
    return config, revision.get("commit"), info.get("build_id"), reasons


def series(entries, model, phase, key, grouped=True, *, identities=None):
    points = {}
    for entry in reversed(entries):
        if model not in entry.models:
            continue
        meta = entry.models[model][1]
        if identities is None:
            config, commit, build, reasons = identity(entry, model)
        else:
            config, commit, build, excluded = identities[entry.path]
            reasons = excluded.copy()
        stats = metric(meta, phase, key)
        sample = stats.get("median")
        if sample is None or not stats.get("steps") or stats.get("covered") != stats["steps"]:
            reasons.append("missing or partial measurement")
        if key == "host_ns" and entry.provenance(model).get("workers", 1) > 1:
            reasons.append("concurrent host timing")
        unique = (
            [entry.path.parent.parent.name, entry.path.name] if reasons or not grouped else None
        )
        group = fingerprint([config, commit, build, phase, key, unique])
        point = points.setdefault(group, Point(history_workload(meta), config, group, reasons))
        point.entries.append(entry)
        if sample is not None:
            point.values.append(sample)
    return list(points.values())
