"""Atomic, machine-readable result bundles for CLI and offline viewers."""

import csv
import json
from io import TextIOWrapper
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZIP_DEFLATED, ZipFile


def bundle(destination, report, tables):
    path = Path(destination)
    if path.suffix.lower() != ".zip":
        raise ValueError("Choose a .zip destination")
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as file:
        temp = Path(file.name)
    try:
        with ZipFile(temp, "w", compression=ZIP_DEFLATED) as archive:
            archive.writestr("report.json", json.dumps(report, allow_nan=False, ensure_ascii=False))
            for key in tables:
                rows = report[key]
                fields = dict.fromkeys(k for row in rows for k in row)
                with (
                    archive.open(f"{key}.csv", "w") as raw,
                    TextIOWrapper(raw, "utf-8", newline="") as out,
                ):
                    writer = csv.writer(out)
                    writer.writerow(fields)
                    for row in rows:
                        writer.writerow(
                            json.dumps(row[k], ensure_ascii=False)
                            if isinstance(row.get(k), (dict, list, tuple))
                            else row.get(k)
                            for k in fields
                        )
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)
