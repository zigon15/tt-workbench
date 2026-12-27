"""Dashboard selection, live capture and offline history for one suite."""

import csv
import json
from io import StringIO
from zipfile import ZipFile

import pytest
from PySide6.QtCore import QEventLoop, Qt, QTimer
from PySide6.QtGui import QContextMenuEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from profiler import jobs
from profiler.api import run_profile
from tt_explorer.analysis.history import catalogue
from tt_explorer.exports.history import export_history
from tt_explorer.exports.performance import export_run
from tt_explorer.runs.menu import model_menu
from tt_explorer.runs.store import delete_entries, edit_label
from tt_explorer.window import Viewer
from tt_trace.artifacts import load, run_id, suite_lock


def test_rerun_from_suite_dashboard(tmp_path, monkeypatch):
    app = QApplication.instance() or QApplication(["test", "-platform", "offscreen"])
    revision = {"commit": "a" * 40, "dirty": False}
    monkeypatch.setattr(
        jobs, "inspect_sources", lambda *a, **kw: ({"workbench": revision.copy()}, {})
    )
    config = {
        "version": 1,
        "workers": 2,
        "profiles": [
            {"version": 1, "experiment": name, "steps": 1, "backward": "none"}
            for name in ("tiny_cnn", "tiny_mlp", "residual_cnn")
        ],
    }
    original = run_profile(config, output=tmp_path)
    assert original.code == 0
    folder = original.path
    revision["commit"] = "b" * 40
    viewer = Viewer(tmp_path, folder)
    viewer.show()
    app.processEvents()
    page = viewer.runs_page
    tree = page.results
    assert page.rerun_models.isVisible() and page.rerun_models.isEnabled()
    assert tree.isColumnHidden(9)
    with suite_lock(folder):
        with pytest.raises(ValueError, match="Another operation"):
            edit_label(tmp_path, page.selected, "name", "Changed")
        with pytest.raises(ValueError, match="Another operation"):
            delete_entries(tmp_path, [page.selected])

    pos = tree.visualItemRect(tree.topLevelItem(1)).intersected(tree.viewport().rect()).center()
    QTest.mouseClick(tree.viewport(), Qt.LeftButton, Qt.ControlModifier, pos)
    assert set(page.selected_models()) == {"tiny_cnn", "tiny_mlp"}
    page.display()
    pos = tree.visualItemRect(tree.topLevelItem(0)).intersected(tree.viewport().rect()).center()
    event = QContextMenuEvent(QContextMenuEvent.Mouse, pos, tree.viewport().mapToGlobal(pos))
    QApplication.sendEvent(tree.viewport(), event)
    menu = app.activePopupWidget()
    assert [a.text() for a in menu.actions()] == [
        "Rerun in suite (2)",
        "Archive selected captures…",
    ]
    loop = QEventLoop()
    results = []
    viewer.profile.completed.connect(lambda code: (results.append(code), loop.quit()))
    QTimer.singleShot(60000, loop.quit)
    menu.actions()[0].trigger()
    menu.close()
    loop.exec()
    assert results == [0], viewer.profile.progress.logs.toPlainText()
    assert page.selected.path == viewer.profile.suite == folder
    assert set(page.selected_models()) == {"tiny_cnn", "tiny_mlp"}
    assert len(list(catalogue(tmp_path))) == 1
    assert "Mixed revisions" in page.source.text()
    assert "Mixed" in page.runs.currentItem().text(7)
    assert [tree.topLevelItem(i).text(9) for i in range(3)] == ["2", "2", "1"]
    assert [tree.topLevelItem(i).text(10) for i in range(3)] == ["b" * 9, "b" * 9, "a" * 9]
    assert page.selected.matches("a" * 20, "suite", False)
    assert page.selected.matches("b" * 20, "suite", False)

    page.select_models(["tiny_mlp"])
    path, meta = page.selected.models["tiny_mlp"]
    prior = folder / "models/tiny_mlp"
    assert meta["run_id"] == run_id(path) != run_id(prior)
    assert meta["fixture_sha256"] == load(prior / "manifest.json")["fixture_sha256"]
    assert page.trend.points[0][1] == meta["benchmark"]["summary"]["step"]["host_ns"]["median"]
    archive = tmp_path / "history.zip"
    export_history(page.visible, archive)
    with ZipFile(archive) as zipfile:
        report = json.loads(zipfile.read("history.json"))
        rows = list(csv.DictReader(StringIO(zipfile.read("history.csv").decode())))
        for row in [*report["metrics"], *rows]:
            changed = row["model"] != "residual_cnn"
            assert int(row["attempt"]) == (2 if changed else 1)
            commits = row["commits"]
            if isinstance(commits, str):
                commits = json.loads(commits)
            assert commits["workbench"] == ("b" if changed else "a") * 40
        samples = list(csv.DictReader(StringIO(zipfile.read("samples.csv").decode())))
        for sample in [*report["samples"], *samples]:
            if sample["model"] == "tiny_mlp":
                assert int(sample["attempt"]) == 2 and sample["run_id"] == meta["run_id"]

    actions = {a.text(): a for a in model_menu(page).actions()}
    actions["Previous attempts"].menu().actions()[0].trigger()
    assert viewer.run.path == prior
    viewer.show_runs()
    assert page.selected.path == folder and page.current_model() == "tiny_mlp"
    compared = []
    monkeypatch.setattr(viewer, "compare_operations", compared.append)
    actions = {a.text(): a for a in model_menu(page).actions()}
    actions["Compare with previous attempt"].trigger()
    assert viewer.run.path == path and compared == [prior]
    for indices in (None, viewer.run.matching(phase="forward")):
        export_run(viewer.run, archive, indices)
        with ZipFile(archive) as zipfile:
            report = json.loads(zipfile.read("report.json"))
            rows = list(csv.DictReader(StringIO(zipfile.read("benchmarks.csv").decode())))
            assert {int(r["attempt"]) for r in [*rows, *report["benchmarks"]]} == {2}
    viewer.show_runs()
    assert page.current_model() == "tiny_mlp"
    viewer.close()
