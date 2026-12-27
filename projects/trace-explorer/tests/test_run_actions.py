"""Exercise the Runs menus on disposable stores, including actual Qt confirmation."""

import json
from zipfile import ZipFile

import pytest
from PySide6.QtCore import QSettings, Qt, QTimer
from PySide6.QtGui import QContextMenuEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import (
    QApplication,
    QDialog,
    QFileDialog,
    QInputDialog,
    QMenu,
    QMessageBox,
    QPlainTextEdit,
)

from tt_explorer.analysis.history import read_entry
from tt_explorer.runs import menu as run_menu
from tt_explorer.runs.store import delete_entries, disk_usage, editable
from tt_explorer.window import Viewer
from tt_trace.artifacts import load, save


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication(["test", "-platform", "offscreen"])


def capture(folder, name="tiny_cnn", **changes):
    folder.mkdir(parents=True)
    meta = {
        "format": 1,
        "run_id": folder.name,
        "experiment": name,
        "backend": "cpu",
        "steps": 1,
        "status": "completed",
        "profile": {"version": 1, "experiment": name, "name": folder.name},
        "provenance": {
            "started_at": "2026-12-26T12:30:00+00:00",
            "repositories": {"workbench": {"commit": "a" * 40}},
        },
        **changes,
    }
    save(folder / "manifest.json", meta)
    (folder / "reports").mkdir()
    save(folder / "reports/events.json", [])
    save(folder / "reports/associations.json", [])
    return folder


def make_suite(root):
    folder = root / "suites" / "suite-id"
    models = ("tiny_cnn", "tiny_mlp")
    for name in models:
        capture(folder / "models" / name, name, run_id=f"suite-id:{name}")
    save(
        folder / "suite.json",
        {
            "version": 1,
            "suite_id": folder.name,
            "status": "completed",
            "models": {name: {"status": "passed"} for name in models},
        },
    )
    save(
        folder / "configuration.json",
        {"version": 1, "profiles": [{"experiment": name, "version": 1} for name in models]},
    )
    return folder


@pytest.fixture
def page(app, tmp_path):
    folder = tmp_path / "runs"
    capture(folder / "single/first")
    capture(folder / "single/second")
    make_suite(folder)
    settings = QSettings(str(tmp_path / "viewer.ini"), QSettings.Format.IniFormat)
    viewer = Viewer(folder, settings=settings)
    viewer.show()
    app.processEvents()
    yield viewer.runs_page
    viewer.close()
    app.processEvents()


def actions(tree, index):
    pos = tree.visualItemRect(tree.topLevelItem(index)).center()
    event = QContextMenuEvent(QContextMenuEvent.Reason.Mouse, pos, tree.viewport().mapToGlobal(pos))
    QApplication.sendEvent(tree.viewport(), event)
    menu = QApplication.activePopupWidget()
    assert isinstance(menu, QMenu)
    result = {a.text().split("\t")[0]: a for a in menu.actions() if not a.isSeparator()}
    menu.close()
    return result


def row(page, name):
    return next(i for i, entry in enumerate(page.visible) if entry.path.name == name)


def test_actions_target_clicked_run(page, monkeypatch):
    index = row(page, "first")
    menu = actions(page.runs, index)
    assert page.selected.path.name == "first"
    menu["Copy run ID"].trigger()
    assert QApplication.clipboard().text() == "first"
    menu["Copy Git commit"].trigger()
    assert QApplication.clipboard().text() == "a" * 40
    menu["Set as baseline"].trigger()
    assert page.pinned == "first" == page.host.settings.value("baseline")
    other = actions(page.runs, row(page, "second"))
    monkeypatch.setattr(
        QInputDialog, "getItem", lambda *args: (next(s for s in args[3] if "first" in s), True)
    )
    other["Compare against…"].trigger()
    assert page.baseline_entry().path.name == "first"
    path = page.selected.path
    preset = load(path / "manifest.json")["profile"]
    monkeypatch.setattr(QInputDialog, "getText", lambda *a, **k: ("New title", True))
    other["Rename…"].trigger()
    assert page.selected.path == path and page.selected.title == "New title"
    assert page.runs.currentItem().text(1) == "New title"
    monkeypatch.setattr(QInputDialog, "getMultiLineText", lambda *a: ("First\nSecond", True))
    actions(page.runs, row(page, "second"))["Edit description…"].trigger()
    assert read_entry(path).description == "First\nSecond"
    assert load(path / "manifest.json")["profile"] == preset
    assert page.selected.path == path and page.baseline_entry().path.name == "first"


def test_bulk_delete_cancel_and_confirm(page, app):
    folder = page.host.output
    first = folder / "single/first"
    suite = folder / "suites/suite-id"
    other = folder / "single/second/manifest.json"
    save(other, {**load(other), "reference": "suite-id:tiny_mlp"})
    actions(page.runs, row(page, "first"))["Set as baseline"].trigger()
    page.runs.setFocus()
    pos = page.runs.visualItemRect(page.runs.topLevelItem(row(page, "suite-id"))).center()
    QTest.mouseClick(
        page.runs.viewport(), Qt.MouseButton.LeftButton, Qt.KeyboardModifier.ControlModifier, pos
    )
    assert {e.path for e in page.selected_entries()} == {first, suite}
    menu = actions(page.runs, row(page, "first"))
    assert "Delete 2 runs…" in menu and "Rename…" not in menu
    dialogs = []

    def answer(accept):
        dialog = app.activeModalWidget()
        dialogs.append(
            (dialog.informativeText(), dialog.detailedText(), dialog.defaultButton().text())
        )
        if accept:
            next(b for b in dialog.buttons() if b.text() == "Delete permanently").click()
        else:
            dialog.reject()

    QTimer.singleShot(0, lambda: answer(False))
    menu["Delete 2 runs…"].trigger()
    assert first.exists() and suite.exists()
    message, details, default = dialogs[0]
    assert "baseline" in message and "second" in message and "model captures" in message
    assert "2026-" in message and "KiB" in message and str(first) in details
    assert default == "Cancel"
    # The offscreen platform leaves the application inactive after a popup.
    page.host.activateWindow()
    page.runs.setFocus()
    app.processEvents()
    QTimer.singleShot(0, lambda: answer(True))
    QTest.keyClick(page.runs, Qt.Key.Key_Delete)
    assert len(dialogs) == 2
    assert not first.exists() and not suite.exists() and other.is_file()
    assert page.pinned == "" == page.host.settings.value("baseline")
    assert page.baseline_entry() is None
    assert [e.path for e in page.visible] == [other.parent]
    assert page.baseline.count() == 2 and page.baseline.itemData(1) == "second"
    assert len(page.trend.points) == 1


def test_model_menu_uses_individual_capture(page, tmp_path, monkeypatch, app):
    actions(page.runs, row(page, "suite-id"))
    menu = actions(page.results, 1)
    assert "Delete run…" not in menu
    menu["Copy run ID"].trigger()
    assert app.clipboard().text() == "suite-id:tiny_mlp"
    calls = []
    monkeypatch.setattr(page.host.profile, "configure", lambda *args: calls.append(args))
    menu["Run again"].trigger()
    assert calls[0][0] == "again" and calls[0][1]["experiment"] == "tiny_mlp"
    dest = tmp_path / "model.zip"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a: (str(dest), ""))
    menu["Export trace…"].trigger()
    assert page.host.export_job.wait(10000)
    app.processEvents()
    with ZipFile(dest) as archive:
        assert json.loads(archive.read("report.json"))["run_id"] == "suite-id:tiny_mlp"
    assert page.host.run is None
    actions(page.results, 1)["Open trace"].trigger()
    assert page.host.run.meta["experiment"] == "tiny_mlp"
    page.host.runs_button.click()
    assert page.selected.suite and page.current_model() == "tiny_mlp"


def test_inspect_run_suite_and_model_without_loading_traces(page, monkeypatch):
    displayed = []

    def inspect(dialog):
        text = dialog.findChild(QPlainTextEdit)
        assert text.isReadOnly()
        displayed.append(json.loads(text.toPlainText()))

    monkeypatch.setattr(QDialog, "exec", inspect)
    actions(page.runs, row(page, "first"))["View configuration…"].trigger()
    assert displayed[-1]["run_id"] == "first"
    actions(page.runs, row(page, "suite-id"))["View configuration…"].trigger()
    assert displayed[-1]["suite"]["suite_id"] == "suite-id"
    assert len(displayed[-1]["configuration"]["profiles"]) == 2
    actions(page.results, 1)["View configuration…"].trigger()
    assert displayed[-1]["run_id"] == "suite-id:tiny_mlp" and page.host.run is None
    page.open_trace()
    assert page.host.project.full == "tiny_mlp · aaaaaaaa"
    title_actions = {a.text(): a for a in page.host.project.actions()}
    title_actions["View configuration…"].trigger()
    assert len(displayed) == 4 and displayed[-1] == displayed[-2]


def test_back_preserves_dashboard_selection_scroll_and_comparison(page, app, monkeypatch):
    for n in range(35):
        capture(page.host.output / f"single/benchmark-{n:02}", provenance={"dirty": True})
    page.host.resize(520, 700)
    page.refresh_button.click()
    page.kind.setCurrentIndex(page.kind.findData("single"))
    page.search.setText("benchmark")
    page.dirty.setChecked(True)
    page.pin.click()
    page.runs.setCurrentItem(page.runs.topLevelItem(22))
    page.baseline.setCurrentIndex(page.baseline.findData("benchmark-25"))
    page.phase.setCurrentIndex(1)
    page.measure.setCurrentIndex(page.measure.findData("calls"))
    app.processEvents()
    for control in (page.new_run, page.open_folder, page.refresh_button):
        assert control.mapTo(page, control.rect().topRight()).x() < page.width()
    entry, baseline = page.selected, page.baseline_entry()
    assert page.pinned != baseline.path.name
    scroll = page.runs.verticalScrollBar()
    scroll.setValue(18)
    previous = scroll.value()
    assert previous > 0
    compared = []
    monkeypatch.setattr(page.host, "compare_operations", compared.append)
    page.compare.click()
    app.processEvents()
    assert page.host.run.path == entry.path and compared == [baseline.path]
    page.host.runs_button.click()
    app.processEvents()
    assert page.isVisible() and page.host.trace_header.isHidden()
    assert page.selected.path == entry.path and page.baseline_entry().path == baseline.path
    assert page.search.text() == "benchmark" and page.dirty.isChecked()
    assert page.kind.currentData() == "single" and scroll.value() == previous
    assert page.phase.currentData() == "forward" and page.measure.currentData() == "calls"


def test_return_to_suite_from_direct_model_launch(page, app):
    suite = page.host.output / "suites/suite-id"
    viewer = Viewer(page.host.output, suite / "models/tiny_mlp")
    viewer.show()
    app.processEvents()
    viewer.runs_button.click()
    assert viewer.runs_page.selected.path == suite
    assert viewer.runs_page.current_model() == "tiny_mlp"
    viewer.close()


def test_protect_active_and_changed_runs(page, monkeypatch):
    manifest = page.host.output / "single/second/manifest.json"
    save(manifest, {**load(manifest), "status": "running"})
    page.reload()
    menu = actions(page.runs, row(page, "second"))
    assert not menu["Delete run…"].isEnabled() and not menu["Rename…"].isEnabled()
    target = page.host.output / "single/first/manifest.json"
    errors = []

    def change_during_confirmation(*args):
        save(target, {**load(target), "status": "running"})
        return True

    monkeypatch.setattr(run_menu, "confirm_delete", change_during_confirmation)
    monkeypatch.setattr(QMessageBox, "warning", lambda *args: errors.append(args[-1]))
    actions(page.runs, row(page, "first"))["Delete run…"].trigger()
    assert target.exists() and errors


def test_only_delete_store_folders_and_do_not_follow_links(tmp_path):
    output = tmp_path / "runs"
    outside = capture(tmp_path / "other/single/external")
    real = capture(output / "tiny_cnn/legacy")
    alias = output / "single/alias"
    alias.parent.mkdir()
    alias.symlink_to(outside, target_is_directory=True)
    (real / "external").symlink_to(outside, target_is_directory=True)
    size = disk_usage(real)
    (outside / "data").write_bytes(b"x" * 50000)
    assert disk_usage(real) == size
    for path in (outside, alias):
        assert not editable(output, read_entry(path))
        with pytest.raises(ValueError):
            delete_entries(output, [read_entry(real), read_entry(path)])
        assert real.exists()
    delete_entries(output, [read_entry(real)])
    assert not real.exists() and (outside / "data").is_file()
