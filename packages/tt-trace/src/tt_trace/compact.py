"""Portable archive data consumed by the offline trace readers."""

import json
import re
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


def traffic_files(run):
    """Stream one dispatch at a time, without extracting files from a saved run."""
    if path := archive_path(run):
        try:
            with ZipFile(path) as archive:
                for name in archive.namelist():
                    if name.startswith("noc/") and name.endswith(".json"):
                        yield name[4:], json.loads(archive.read(name))
        except BadZipFile as exc:
            raise ValueError(f"Invalid measurement archive: {path}") from exc
    else:
        for file in sorted((run / "traces/noc").glob("noc_trace*.json")):
            if re.fullmatch(r"noc_trace_dev\d+.*_ID\d+\.json", file.name):
                yield file.name, load(file)
