"""Atomic, streaming ZIP writers for all Explorer exports."""

import csv
import json
from contextlib import contextmanager
from io import TextIOWrapper
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZIP_DEFLATED, ZipFile


@contextmanager
def archive_writer(destination):
    path = Path(destination)
    if path.suffix.lower() != ".zip":
        raise ValueError("Export filename must end in .zip")
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temp = Path(stream.name)
    try:
        with ZipFile(temp, "w", compression=ZIP_DEFLATED) as archive:
            yield archive
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def encode(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def write_csv(archive, name, rows, fields):
    with (
        archive.open(f"{name}.csv", "w", force_zip64=True) as raw,
        TextIOWrapper(raw, "utf-8", newline="") as stream,
    ):
        writer = csv.writer(stream)
        writer.writerow(fields)
        for row in rows:
            writer.writerow(
                encode(v) if isinstance(v, (tuple, list, dict)) else v
                for v in (row[k] for k in fields)
            )
