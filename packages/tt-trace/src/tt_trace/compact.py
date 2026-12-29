"""Portable archive data consumed by the offline trace readers."""

import json
import re
from contextlib import contextmanager
from zipfile import BadZipFile, ZipFile

from .artifacts import load

SNAPSHOT = "reports/measurements.zip"
VERSION = 1


def archive_path(run):
    path = run / SNAPSHOT
    manifest = run / "manifest.json"
    if manifest.is_file() and (archive := load(manifest).get("archive")):
        if archive.get("version") != VERSION or not path.is_file():
            raise ValueError(f"Missing or unsupported measurement archive: {path}")
        return path
    return None


def read_header(path):
    try:
        with ZipFile(path) as archive:
            data = json.loads(archive.read("measurements.json"))
    except (BadZipFile, KeyError) as exc:
        raise ValueError(f"Invalid measurement archive: {path}") from exc
    if data.get("version") != VERSION:
        raise ValueError("Unsupported measurement archive version")
    return data


@contextmanager
def traffic_index(run):
    """Open the trace directory once, deferring decompression until a dispatch is selected."""
    if path := archive_path(run):
        try:
            with ZipFile(path) as archive:
                names = [
                    n[4:]
                    for n in archive.namelist()
                    if n.startswith("noc/") and n.endswith(".json")
                ]
                yield names, lambda name: json.loads(archive.read("noc/" + name))
        except BadZipFile as exc:
            raise ValueError(f"Invalid measurement archive: {path}") from exc
    else:
        root = run / "traces/noc"
        names = [
            file.name
            for file in sorted(root.glob("noc_trace*.json"))
            if re.fullmatch(r"noc_trace_dev\d+.*_ID\d+\.json", file.name)
        ]
        yield names, lambda name: load(root / name)


def traffic_files(run):
    """Stream one dispatch at a time, without extracting files from a saved run."""
    with traffic_index(run) as (names, read):
        for name in names:
            yield name, read(name)
