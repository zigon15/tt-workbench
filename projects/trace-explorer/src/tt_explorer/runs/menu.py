"""Context actions for the Runs dashboard and individual suite captures."""

import json

from PySide6.QtCore import Qt, QThread, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QApplication,
    QDialog,
    QInputDialog,
    QMenu,
    QMessageBox,
    QPlainTextEdit,
    QProgressDialog,
    QVBoxLayout,
)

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
from tt_trace.archive import archive_runs, plan_archive
from tt_trace.artifacts import load, model_path, run_id
from tt_trace.history import LABELS, classify_many, migration
from tt_trace.layout import read_stores


def view_configuration(parent, meta, suite=None):
    data = meta
    if suite:
        try:
            data = {"configuration": load(suite / "configuration.json"), "suite": meta}
        except FileNotFoundError:
            pass  # An incomplete suite can still have useful metadata.
        except (OSError, ValueError) as exc:
            QMessageBox.warning(parent, "Cannot read suite configuration", str(exc))
            return
    dialog = QDialog(parent)
    dialog.setWindowTitle("Suite configuration" if suite else "Run configuration")
    dialog.resize(640, 540)
    layout = QVBoxLayout(dialog)
    text = QPlainTextEdit(json.dumps(data, indent=2, ensure_ascii=False))
    text.setReadOnly(True)
    layout.addWidget(text)
    dialog.exec()
    dialog.deleteLater()


def can_change(page, entries):
    return (
        bool(entries)
        and not page.host.profile.action
        and not page.host.export_job
        and not page.host.archive_job
        and all(editable(page.host.output, entry) for entry in entries)
    )


class ArchiveJob(QThread):
    progress = Signal(str)

    def __init__(self, plan):
        super().__init__()
        self.plan = plan
        self.error = None
        self.saved = 0

    def run(self):
        try:
            self.saved = archive_runs(
                self.plan, lambda i, n, name: self.progress.emit(f"Archiving {i} of {n} · {name}")
            )
        except Exception as exc:  # noqa: BLE001 - surface worker errors on the GUI thread
            self.error = str(exc)


def archive_selection(page, entries, *, models=(), previous_only=False):
    if not can_change(page, entries):
        return
    try:
        for entry in entries:
            check_entry(page.host.output, entry)
        plan = plan_archive(
            page.host.output,
            [e.path.name for e in entries],
            models=models,
            previous_only=previous_only,
        )
    except (OSError, ValueError, KeyError, TypeError) as exc:
        QMessageBox.warning(page, "Cannot archive selection", str(exc))
        return
    if not plan.captures:
        QMessageBox.information(page, "Archive", "No unarchived captures in this selection.")
        return
    box = QMessageBox(page)
    box.setWindowTitle("Archive saved runs")
    box.setTextFormat(Qt.TextFormat.PlainText)
    box.setIcon(QMessageBox.Icon.Warning)
    count = len(plan.captures)
    box.setText(f"Archive {count} capture{'s' if count != 1 else ''} ({size_text(plan.size)})?")
    box.setInformativeText(
        f"Up to {size_text(plan.removable)} can be reclaimed before compression costs. "
        "Results, comparisons, CPU fixtures and settings stay available. "
        "Raw profiler logs and output tensors are permanently removed. "
        "Replay and tensor comparison require a new capture."
    )
    box.setDetailedText("\n".join(f"{run_id(c.path)} · {size_text(c.size)}" for c in plan.captures))
    confirm = box.addButton("Archive", QMessageBox.ButtonRole.DestructiveRole)
    cancel = box.addButton(QMessageBox.StandardButton.Cancel)
    box.setDefaultButton(cancel)
    box.setEscapeButton(cancel)
    box.exec()
    accepted = box.clickedButton() == confirm
    box.deleteLater()
    if not accepted or not can_change(page, entries):
        return
    job = ArchiveJob(plan)
    page.host.archive_job = job
    progress = QProgressDialog("Preparing archive…", "", 0, 0, page)
    progress.setWindowTitle("Archive saved runs")
    progress.setWindowModality(Qt.WindowModality.WindowModal)
    progress.setCancelButton(None)
    progress.setWindowFlag(Qt.WindowType.WindowCloseButtonHint, False)
    progress.setMinimumDuration(0)
    job.progress.connect(progress.setLabelText)

    def finished():
        progress.close()
        progress.deleteLater()
        page.host.archive_job = None
        page.reload(keep_filters=True)
        if job.error:
            QMessageBox.warning(
                page, "Archive interrupted", job.error + "\nRun Archive again to resume cleanup."
            )
        else:
            page.host.status.setText(f"Archived {count} · {size_text(job.saved)} freed")
            page.host.status.show()
        job.deleteLater()

    job.finished.connect(finished)
    progress.show()
    job.start()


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


def classify_runs(page, changes):
    try:
        classify_many(page.host.output, changes)
        page.reload(keep_filters=True)
    except (OSError, ValueError) as exc:
        QMessageBox.warning(page, "Cannot classify run", str(exc))


def review_history(page):
    changes = list(migration(page.entries))
    if not changes:
        QMessageBox.information(page, "Review history", "No legacy categories to save.")
        return
    review = QMessageBox(page)
    review.setWindowTitle("Review history")
    review.setText(f"Save {len(changes)} inferred categories across the displayed stores?")
    review.setInformativeText(
        "See details for each proposed change. This writes reversible history labels only. "
        "Choose Classify history → Automatic to remove a label."
    )
    review.setDetailedText(
        "\n".join(
            f"{e.path.parent.parent.name}/{e.path.name} → {LABELS[p]} · {e.classification[1]}"
            for e, p in changes
        )
    )
    review.setStandardButtons(QMessageBox.StandardButton.Apply | QMessageBox.StandardButton.Cancel)
    review.setDefaultButton(QMessageBox.StandardButton.Cancel)
    if review.exec() == QMessageBox.StandardButton.Apply:
        classify_runs(page, changes)


def run_menu(page, entries):
    menu = QMenu(page)
    mutable = can_change(page, entries)
    if len(entries) == 1:
        entry = entries[0]
        choices = [
            e
            for e in page.entries
            if e.path != entry.path
            and not e.active
            and e.models.keys() & entry.models.keys()
            and (page.history.currentData() != "benchmark" or e.scope == "benchmark")
        ]
        menu.addAction("Open suite" if entry.suite else "Open run", page.open_run)
        menu.addAction(
            "View configuration…",
            lambda: view_configuration(page, entry.meta, entry.path if entry.suite else None),
        )
        menu.addAction("Compare against…", lambda: choose_baseline(page, choices)).setEnabled(
            bool(choices)
        )
        menu.addAction("Set as baseline", page.set_baseline).setEnabled(not entry.active)
        menu.addSeparator()
        menu.addAction("Run again", page.rerun.click)
        menu.addAction("Duplicate and edit…", page.edit.click)
        if entry.suite:
            menu.addAction("Retry unfinished…", page.retry.click).setEnabled(page.retry.isEnabled())
            if any(m.get("device_timing") and not m.get("noc") for _, m in entry.models.values()):
                menu.addAction(
                    "Confirm fastest variants…", lambda: page.configure("confirm")
                ).setEnabled(not entry.active and page.edit.isEnabled())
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
    if entries and all(
        not e.active and e.path.parent.parent in read_stores(page.host.output) for e in entries
    ):
        history = menu.addMenu("Classify history")
        for purpose, label in {**LABELS, None: "Automatic"}.items():
            history.addAction(
                label,
                lambda checked=False, p=purpose: classify_runs(page, [(e, p) for e in entries]),
            )
    menu.addSeparator()
    archive = "Archive run…" if len(entries) == 1 else f"Archive {len(entries)} runs…"
    menu.addAction(archive, lambda: archive_selection(page, entries)).setEnabled(
        mutable and any(e.storage != "Archived" for e in entries)
    )
    if (
        len(entries) == 1
        and entries[0].suite
        and any(entries[0].previous(n) for n in entries[0].models)
    ):
        menu.addAction(
            "Archive previous attempts…",
            lambda: archive_selection(page, entries, previous_only=True),
        ).setEnabled(mutable and entries[0].storage != "Archived")
    label = "Delete run…" if len(entries) == 1 else f"Delete {len(entries)} runs…"
    menu.addAction(f"{label}\tDel", lambda: remove_runs(page, entries)).setEnabled(mutable)
    return menu


def previous_attempts(page, menu, name, current):
    entry = page.selected
    previous = entry.previous(name)
    if not previous:
        return
    history = menu.addMenu("Previous attempts")
    for number, job in reversed(list(enumerate(previous, 1))):
        path = model_path(entry.path, name, job)
        label = f"Attempt {number} · {job['status']}"
        try:
            meta = load(path / "manifest.json")
        except (OSError, ValueError):
            history.addAction(f"{label} · unavailable").setEnabled(False)
            continue
        info = meta.get("provenance", {})
        repos = info.get("repositories", {})
        repo = repos.get("tt-mlir") or repos.get("workbench", {})
        commit = repo.get("commit", "—")[:9] + ("*" if repo.get("dirty") else "")
        label += f" · {info.get('started_at', '')} · {commit}"
        history.addAction(label, lambda checked=False, p=path: page.host.select_run(p))

    baseline = model_path(entry.path, name, previous[-1])

    def compare():
        page.host.select_run(current)
        if page.host.run:
            page.host.compare_operations(baseline)

    menu.addAction("Compare with previous attempt", compare).setEnabled(
        bool(current and (baseline / "manifest.json").is_file())
    )


def model_menu(page):
    menu = QMenu(page)
    name = page.current_model()
    path, meta = page.selected.models[name]
    if page.selected.suite:
        page.update_model_actions()
        button = page.rerun_models
        menu.addAction(button.text(), button.click).setEnabled(button.isEnabled())
        selected = page.selected_models()
        entry = page.selected
        menu.addAction(
            "Archive selected captures…", lambda: archive_selection(page, [entry], models=selected)
        ).setEnabled(
            can_change(page, [entry])
            and any(
                entry.models[k][0]
                and entry.models[k][1].get("archive", {}).get("state") != "complete"
                for k in selected
            )
        )
        if len(page.selected_models()) > 1:
            return menu
        previous_attempts(page, menu, name, path)
        peers = [
            (key, other)
            for key, (other, info) in page.selected.models.items()
            if key != name and other and info.get("experiment") == meta.get("experiment")
        ]
        if path and peers:
            variants = menu.addMenu("Compare with variant")

            def compare(baseline):
                page.host.select_run(path)
                if page.host.run:
                    page.host.compare_operations(baseline)

            for key, other in peers:
                variants.addAction(key, lambda checked=False, p=other: compare(p))
        menu.addSeparator()
    menu.addAction("Open trace", page.open_trace).setEnabled(bool(path))
    menu.addAction("View configuration…", lambda: view_configuration(page, meta)).setEnabled(
        bool(path)
    )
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
