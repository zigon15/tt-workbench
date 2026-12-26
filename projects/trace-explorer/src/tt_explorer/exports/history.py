"""Write benchmark history and samples for the selected runs."""

from tt_explorer.analysis.history import history_rows
from tt_explorer.exports.archive import archive_writer, encode, write_csv
from tt_trace.benchmarks import METRICS


def export_history(entries, destination, baseline=None, threshold=5):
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
    with archive_writer(destination) as archive:
        archive.writestr("history.json", encode(report))
        write_csv(archive, "history", rows, rows[0].keys())
        write_csv(
            archive,
            "samples",
            samples,
            samples[0].keys() if samples else ("run", "model", "step", "phase", *METRICS),
        )
