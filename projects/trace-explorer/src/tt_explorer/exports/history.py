"""Write benchmark history and samples for the selected runs."""

from tt_explorer.analysis.history import history_rows
from tt_explorer.exports.archive import archive_writer, encode, write_checks, write_csv
from tt_trace.benchmarks import METRICS
from tt_trace.checks import read_checks


def export_history(entries, destination, baseline=None, threshold=5, *, grouped=True):
    entries = list(entries)
    if len({e.path.name for e in entries}) != len(entries):
        raise ValueError("Duplicate run IDs across stores. Export the selections separately.")
    rows = list(history_rows(entries, baseline, threshold, grouped=grouped))
    if not rows:
        raise ValueError("No runs match the selected filters")
    samples = [
        {
            "run": e.path.name,
            "model": name,
            "experiment": m.get("experiment", name),
            "variant": m.get("variant"),
            "run_id": m.get("run_id"),
            "attempt": e.attempt(name),
            **sample,
        }
        for e in entries
        for name, (_, m) in e.models.items()
        for sample in m.get("benchmark", {}).get("samples", [])
    ]
    report = {
        "version": 1,
        "grouped": grouped,
        "threshold_pct": threshold,
        "metrics": rows,
        "samples": samples,
        "baseline": baseline.path.name if baseline else None,
        "runs": {e.path.name: {k: m for k, (_, m) in e.models.items()} for e in entries},
        "checks": [],
        "gradient_steps": [],
    }
    for entry in entries:
        for model, (path, meta) in entry.models.items():
            if path is None:
                continue
            comparison = read_checks(path)
            identity = {
                "run": entry.path.name,
                "model": model,
                "experiment": meta.get("experiment", model),
                "variant": meta.get("variant"),
                "run_id": meta.get("run_id"),
                "attempt": entry.attempt(model),
            }
            for source, key in (("tensors", "checks"), ("gradient_steps", "gradient_steps")):
                report[key].extend({**row, **identity} for row in comparison.get(source, []))
    with archive_writer(destination) as archive:
        archive.writestr("history.json", encode(report))
        write_checks(archive, report, history=True)
        write_csv(archive, "history", rows, rows[0].keys())
        write_csv(
            archive,
            "samples",
            samples,
            samples[0].keys()
            if samples
            else (
                "run",
                "model",
                "experiment",
                "variant",
                "run_id",
                "attempt",
                "step",
                "phase",
                *METRICS,
            ),
        )
