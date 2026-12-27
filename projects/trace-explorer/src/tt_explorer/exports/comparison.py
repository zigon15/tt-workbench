"""Write a matched comparison as JSON and CSV."""

from tt_explorer.exports.archive import archive_writer, encode, write_csv


def export_comparison(report, destination):
    with archive_writer(destination) as archive:
        archive.writestr("comparison.json", encode(report))
        for table in ("metrics", "groups"):
            write_csv(archive, table, report[table], report["metrics"][0].keys())
        write_csv(archive, "settings", report["settings"], ["setting", "baseline", "candidate"])
        for key in ("layer_changes", "ir_changes"):
            rows = report[key]
            write_csv(
                archive,
                key,
                rows,
                rows[0].keys() if rows else ["layer" if key == "layer_changes" else "operation"],
            )
