"""Guard edits and deletion of whole captures in the selected run store."""

import os
import shutil
from pathlib import Path

from tt_explorer.analysis.history import read_entry
from tt_trace.artifacts import load, save


def editable(output, entry):
    path = entry.path
    if path.parent.parent != output.resolve() or path.parent.is_symlink() or path.is_symlink():
        return False
    if entry.suite:
        valid = path.parent.name == "suites"
    else:
        valid = path.parent.name in ("single", entry.meta["experiment"])
    marker = path / ("suite.json" if entry.suite else "manifest.json")
    return valid and not entry.active and marker.is_file() and not marker.is_symlink()


def check_entry(output, entry):
    if not editable(output, entry):
        raise ValueError(f"Only inactive runs in this store can be changed: {entry.path}")
    current = read_entry(entry.path)
    if current.active or current.meta != entry.meta or current.suite != entry.suite:
        raise ValueError(f"Run changed since it was listed. Refresh and try again: {entry.path}")


def edit_label(output, entry, field, text):
    check_entry(output, entry)
    if field not in ("name", "description") or (field == "name" and not text.strip()):
        raise ValueError("Enter a nonempty name.")
    # Keep the folder ID, recorded preset and references intact.
    marker = entry.path / ("suite.json" if entry.suite else "manifest.json")
    save(marker, {**entry.meta, field: text.strip()})


def disk_usage(folder):
    """Allocated bytes, without following links to sources or toolchains."""
    total = 0
    for root, dirs, files in os.walk(folder):
        for name in dirs + files:
            total += (Path(root) / name).lstat().st_blocks * 512
    return total


def references(entries, targets):
    """Find saved baselines, retry origins and CPU fixtures, including suite members."""
    paths = {e.path for e in targets}
    ids = {p.name for p in paths}
    for entry in targets:
        for name, (path, meta) in entry.models.items():
            if path:
                ids.add(str(path))
            if meta.get("run_id"):
                ids.add(meta["run_id"])
            if entry.suite:
                ids.add(f"{entry.path.name}:{name}")
        ids.add(str(entry.path))
    for other in entries:
        if other.path in paths:
            continue
        links = [other.meta.get("baseline"), other.meta.get("retry_of")]
        for _, meta in other.models.values():
            links.extend(
                (
                    meta.get("reference"),
                    meta.get("reference_id"),
                    meta.get("profile", {}).get("reference"),
                )
            )
        if other.suite and (other.path / "configuration.json").is_file():
            config = load(other.path / "configuration.json")
            links.extend(p.get("reference") for p in config.get("profiles", []))
        if any(link in ids for link in links if isinstance(link, str)):
            yield other


def delete_entries(output, entries):
    # Recheck the entire selection after the confirmation dialog. Never derive
    # a deletion path from a manifest's run ID, model names or references.
    for entry in entries:
        check_entry(output, entry)
    for entry in entries:
        shutil.rmtree(entry.path)
