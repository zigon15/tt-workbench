"""Context actions for the Runs dashboard and individual suite captures."""

from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import QApplication, QInputDialog, QMenu, QMessageBox

from tt_explorer.analysis.history import catalogue
from tt_explorer.analysis.operations import size_text
from tt_explorer.runs.store import (
    check_entry,
    delete_entries,
    disk_usage,
    edit_label,
    editable,
    references,
)
from tt_trace.artifacts import run_id


def can_change(page, entries):
    return (
        bool(entries)
        and not page.host.profile.action
        and not page.host.export_job
        and all(editable(page.host.output, entry) for entry in entries)
    )


def confirm_delete(page, entries, warnings):
    count = len(entries)
    rows = []
    total = 0
    for entry in entries:
        size = disk_usage(entry.path)
        total += size
        rows.append(f"{entry.title} · {entry.date} · {size_text(size)}")
    details = rows[:5]
    if count > 5:
        details.append(f"… and {count - 5} more. See Details for all folders.")
    if any(e.suite for e in entries):
        details.append("Deleting a suite removes all its model captures.")
    details.extend(warnings)
    details.append("This permanently removes the selected folders and their contents.")
    box = QMessageBox(page)
    box.setWindowTitle("Delete saved runs")
    box.setTextFormat(Qt.TextFormat.PlainText)
    box.setIcon(QMessageBox.Icon.Warning)
    what = "this run" if count == 1 else f"{count} runs"
    box.setText(f"Delete {what} ({size_text(total)})?")
    box.setInformativeText("\n\n".join(details))
    box.setDetailedText("\n".join(f"{row}\n{e.path}" for row, e in zip(rows, entries)))
    delete = box.addButton("Delete permanently", QMessageBox.ButtonRole.DestructiveRole)
    cancel = box.addButton(QMessageBox.StandardButton.Cancel)
    box.setDefaultButton(cancel)
    box.setEscapeButton(cancel)
    box.exec()
    accepted = box.clickedButton() == delete
    box.deleteLater()
    return accepted


def remove_runs(page, entries):
    if not can_change(page, entries):
        return
    output = page.host.output
    try:
        for entry in entries:
            check_entry(output, entry)
        warnings = []
        if any(e.path.name in (page.pinned, page.baseline.currentData()) for e in entries):
            warnings.append("The selection includes a baseline.")
        linked = list(references(catalogue(output), entries))
        if linked:
            names = ", ".join(e.title for e in linked[:4])
            if len(linked) > 4:
                names += f" and {len(linked) - 4} more"
            warnings.append(
                f"Other runs reference this selection: {names}. Those links will break."
            )
        if not confirm_delete(page, entries, warnings):
            return
        delete_entries(output, entries)
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        QMessageBox.warning(page, "Could not delete all selected runs", str(exc))
    if any(e.path.name == page.pinned and not e.path.exists() for e in entries):
        page.pin_baseline("")
    page.reload(keep_filters=True)


def edit_run(page, entry, field):
    if field == "name":
        text, ok = QInputDialog.getText(page, "Rename run", "Name", text=entry.title)
    else:
        text, ok = QInputDialog.getMultiLineText(
            page, "Edit description", "Description", entry.description
        )
    if not ok:
        return
    try:
        edit_label(page.host.output, entry, field, text)
        page.reload(entry.path, keep_filters=True)
    except (OSError, ValueError, KeyError) as exc:
        QMessageBox.warning(page, "Cannot edit run", str(exc))


def choose_baseline(page, choices):
    labels = [f"{e.title} · {e.date} · {e.path.name}" for e in choices]
    label, ok = QInputDialog.getItem(page, "Compare runs", "Baseline", labels, 0, False)
    if ok:
        entry = choices[labels.index(label)]
        page.baseline.setCurrentIndex(page.entries.index(entry) + 1)
        page.results.setFocus()


def open_folder(page, path):
    if not path.is_dir() or not QDesktopServices.openUrl(QUrl.fromLocalFile(str(path))):
        QMessageBox.warning(page, "Cannot open folder", str(path))


def copy_action(menu, title, text):
    menu.addAction(title, lambda: QApplication.clipboard().setText(text))


def run_menu(page, entries):
    menu = QMenu(page)
    mutable = can_change(page, entries)
    if len(entries) == 1:
        entry = entries[0]
        choices = [
            e
            for e in page.entries
            if e.path != entry.path and not e.active and e.models.keys() & entry.models.keys()
        ]
        menu.addAction("Open suite" if entry.suite else "Open run", page.open_run)
        menu.addAction("Compare against…", lambda: choose_baseline(page, choices)).setEnabled(
            bool(choices)
        )
        menu.addAction("Set as baseline", page.set_baseline).setEnabled(not entry.active)
        menu.addSeparator()
        menu.addAction("Run again", page.rerun.click)
        menu.addAction("Duplicate and edit…", page.edit.click)
        if entry.suite:
            menu.addAction("Retry unfinished…", page.retry.click).setEnabled(page.retry.isEnabled())
        menu.addSeparator()
        menu.addAction("Rename…", lambda: edit_run(page, entry, "name")).setEnabled(mutable)
        menu.addAction(
            "Edit description…", lambda: edit_run(page, entry, "description")
        ).setEnabled(mutable)
        menu.addAction("Open containing folder", lambda: open_folder(page, entry.path))
        copy_action(menu, "Copy run ID", entry.path.name)
        commits = {k: v["commit"] for k, v in entry.revisions.items() if v.get("commit")}
        if len(commits) == 1:
            copy_action(menu, "Copy Git commit", next(iter(commits.values())))
        else:
            revisions = menu.addMenu("Copy Git commit")
            revisions.setEnabled(bool(commits))
            for name, sha in commits.items():
                copy_action(revisions, f"{name} · {sha[:9]}", sha)
        if entry.suite:
            menu.addAction("Export suite…", lambda: page.export_entries(entries, entry.path.name))
        else:
            menu.addAction("Export run…", lambda: page.host.export_capture(entry.path)).setEnabled(
                not entry.active and not page.host.export_job
            )
    else:
        copy_action(menu, "Copy run IDs", "\n".join(e.path.name for e in entries))
        menu.addAction("Export selected runs…", lambda: page.export_entries(entries, "selection"))
    menu.addSeparator()
    label = "Delete run…" if len(entries) == 1 else f"Delete {len(entries)} runs…"
    menu.addAction(f"{label}\tDel", lambda: remove_runs(page, entries)).setEnabled(mutable)
    return menu


def model_menu(page):
    menu = QMenu(page)
    name = page.current_model()
    path, meta = page.selected.models[name]
    menu.addAction("Open trace", page.open_trace).setEnabled(bool(path))
    menu.addAction("Compare operations…", lambda: page.open_trace(True)).setEnabled(bool(path))
    menu.addSeparator()
    for title, mode in (("Run again", "again"), ("Duplicate and edit…", "duplicate")):
        menu.addAction(
            title, lambda checked=False, action=mode: page.host.profile.configure(action, meta)
        ).setEnabled(bool(path))
    menu.addSeparator()
    if path:
        menu.addAction("Open containing folder", lambda: open_folder(page, path))
        copy_action(menu, "Copy run ID", run_id(path))
    menu.addAction("Export trace…", lambda: page.host.export_capture(path)).setEnabled(
        bool(path) and meta.get("status") != "running" and not page.host.export_job
    )
    return menu
