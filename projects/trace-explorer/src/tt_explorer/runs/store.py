"""Guard edits and deletion of whole captures in the selected run store."""

import shutil
from contextlib import ExitStack

from tt_explorer.analysis.history import read_entry
from tt_trace.archive import disk_usage
from tt_trace.artifacts import load, model_path, run_id, save, suite_lock
from tt_trace.layout import read_stores

__all__ = ["check_entry", "delete_entries", "disk_usage", "edit_label", "editable", "references"]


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
    if field not in ("name", "description") or (field == "name" and not text.strip()):
        raise ValueError("Enter a nonempty name.")
    with suite_lock(entry.path):
        check_entry(output, entry)
        # Keep the folder ID, recorded preset and references intact.
        marker = entry.path / ("suite.json" if entry.suite else "manifest.json")
        save(marker, {**entry.meta, field: text.strip()})


def classify(output, entry, purpose):
    """A reversible sidecar, never part of the recorded suite or its model manifests."""
    store = entry.path.parent.parent
    if store not in read_stores(output) or purpose not in (
        "benchmark",
        "diagnostic",
        "unclassified",
        None,
    ):
        raise ValueError("Choose a run in a registered store and a valid purpose")
    with suite_lock(entry.path):
        check_entry(store, entry)
        marker = entry.path / "history-purpose.json"
        if purpose is None:
            marker.unlink(missing_ok=True)
        else:
            save(marker, purpose)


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
                for job in entry.previous(name):
                    prior = model_path(entry.path, name, job)
                    ids.update((str(prior), run_id(prior)))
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
    with ExitStack() as stack:
        for entry in entries:
            if not editable(output, entry):
                raise ValueError(f"Only inactive runs in this store can be changed: {entry.path}")
            stack.enter_context(suite_lock(entry.path))
            check_entry(output, entry)
        for entry in entries:
            shutil.rmtree(entry.path)
