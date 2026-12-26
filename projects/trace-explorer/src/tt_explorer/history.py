"""Read the profiling catalogue without opening traces or importing PyTorch."""

import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZIP_DEFLATED, ZipFile

from tt_trace.artifacts import READABLE_FORMATS, load, sort_key
from tt_trace.benchmarks import METRICS, compare_metric, metric

from .export import encode, write_csv


@dataclass
class Entry:
    path: Path
    meta: dict
    models: dict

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

    @property
    def revisions(self):
        return self.meta.get("provenance", {}).get("repositories", {})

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
        if kind and kind != ("suite" if self.suite else "single"):
            return False
        if dirty and not self.meta.get("provenance", {}).get("dirty"):
            return False
        text = " ".join(
            [
                self.title,
                self.path.name,
                self.status,
                *self.models,
                *(
                    f"{name} {info.get('branch')} {info.get('commit')} {info.get('subject')}"
                    for name, info in self.revisions.items()
                ),
                *(str(meta.get("backend", "")) for _, meta in self.models.values()),
                self.description,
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
            if not re.fullmatch(r"[a-zA-Z0-9_-]+", name):
                raise ValueError("Invalid model directory")
            run = path / "models" / name
            if (run / "manifest.json").is_file():
                meta = load(run / "manifest.json")
                if suite.get("source_changed"):
                    meta["source_changed"] = True
                models[name] = (run, meta)
            else:
                models[name] = (None, {**job, "experiment": name})
        return Entry(path, suite, models)
    meta = load(path / "manifest.json")
    if meta.get("format") not in READABLE_FORMATS:
        raise ValueError("Unsupported run format")
    return Entry(path, meta, {meta["experiment"]: (path, meta)})


def catalogue(output):
    output = output.resolve()
    paths = [p.parent for p in output.glob("*/*/manifest.json")]
    paths.extend(p.parent for p in output.glob("suites/*/suite.json"))
    for folder in sorted(paths, key=sort_key, reverse=True):
        try:
            yield read_entry(folder)
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            continue


def history_rows(entries, baseline=None, threshold=5):
    for entry in entries:
        for name, (_, meta) in entry.models.items():
            before = baseline.models.get(name, (None, {}))[1] if baseline else {}
            for phase in ("step", "forward", "backward"):
                for key, (_, unit) in METRICS.items():
                    stats = metric(meta, phase, key)
                    comparison = compare_metric(before, meta, phase, key, threshold)
                    if not before:
                        comparison["warnings"] = ["No matching baseline"] if baseline else []
                    yield {
                        "run": entry.path.name,
                        "run_id": meta.get("run_id"),
                        "date": entry.date,
                        "model": name,
                        "phase": phase,
                        "metric": key,
                        "unit": unit,
                        "status": meta.get("status"),
                        "source_changed": meta.get("source_changed", False),
                        "cancelled": meta.get("cancelled", False),
                        "numeric_pass": meta.get("numeric_pass"),
                        "dirty": entry.meta.get("provenance", {}).get("dirty"),
                        "commits": {k: v["commit"] for k, v in entry.revisions.items()},
                        "build_id": meta.get("provenance", {}).get("build_id"),
                        "fixture_sha256": meta.get("fixture_sha256"),
                        "workers": meta.get("provenance", {}).get("workers"),
                        "baseline_id": before.get("run_id"),
                        "threshold_pct": threshold,
                        "min": stats.get("min"),
                        "max": stats.get("max"),
                        "covered": stats.get("covered"),
                        "steps": stats.get("steps"),
                        "fallbacks": meta.get("fallbacks"),
                        **comparison,
                    }


def export_history(entries, destination, baseline=None, threshold=5):
    path = Path(destination)
    if path.suffix.lower() != ".zip":
        raise ValueError("Choose a .zip filename")
    path.parent.mkdir(parents=True, exist_ok=True)
    entries = list(entries)
    rows = list(history_rows(entries, baseline, threshold))
    if not rows:
        raise ValueError("No runs match the selected filters")
    samples = [
        {"run": e.path.name, "model": name, **sample}
        for e in entries
        for name, (_, m) in e.models.items()
        for sample in m.get("benchmark", {}).get("samples", [])
    ]
    report = {
        "version": 1,
        "threshold_pct": threshold,
        "metrics": rows,
        "samples": samples,
        "baseline": baseline.path.name if baseline else None,
        "runs": {e.path.name: {k: m for k, (_, m) in e.models.items()} for e in entries},
    }
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temp = Path(stream.name)
    try:
        with ZipFile(temp, "w", compression=ZIP_DEFLATED) as archive:
            archive.writestr("history.json", encode(report))
            write_csv(archive, "history", rows, rows[0].keys())
            write_csv(
                archive,
                "samples",
                samples,
                samples[0].keys() if samples else ("run", "model", "step", "phase", *METRICS),
            )
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)
