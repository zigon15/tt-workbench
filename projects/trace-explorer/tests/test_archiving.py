import json
from zipfile import ZipFile

import pytest
from PySide6.QtCore import QEventLoop, QTimer
from PySide6.QtWidgets import QApplication, QMessageBox

from tt_explorer.analysis.comparison import compare_runs
from tt_explorer.analysis.data import Run
from tt_explorer.analysis.history import history_rows, read_entry
from tt_explorer.exports.performance import export_run
from tt_explorer.runs.cleanup import CleanupDialog
from tt_explorer.runs.menu import archive_selection
from tt_explorer.window import Viewer
from tt_trace import archive
from tt_trace.archive import archive_runs, plan_archive
from tt_trace.artifacts import load


def test_review_storage_is_read_only_and_filterable(trace, profile, tmp_path, app):
    viewer = Viewer(tmp_path)
    page = viewer.runs_page
    page.pinned = "trial"
    dialog = CleanupDialog(page)
    assert dialog.job.wait(5000)
    app.processEvents()
    assert dialog.job is None and dialog.table.topLevelItemCount() == 1
    assert "explicitly kept" in dialog.reason.text()
    dialog.scope.setCurrentText("Eligible")
    assert not dialog.copy.isEnabled()
    dialog.scope.setCurrentText("Keep")
    dialog.search.setText("trial")
    dialog.copy.click()
    assert QApplication.clipboard().text() == "trial"
    dialog.search.setText("unmatched")
    assert not dialog.copy.isEnabled()
    dialog.refresh.click()
    dialog.close()
    assert profile.is_file() and not (trace / archive.SNAPSHOT).exists()
    viewer.close()


def test_archive_maintains_comparisons_and_exports(trace, profile, tmp_path):
    before = Run(trace)
    totals = list(history_rows([read_entry(trace)]))
    plan = plan_archive(tmp_path, ["trial"])
    assert plan.removable > 0 and profile.is_file()
    archive_runs(plan)
    assert not profile.exists()
    assert not list((trace / "traces/noc").glob("noc_trace*.json"))
    assert read_entry(trace).storage == "Archived"
    after = Run(trace)
    assert before.stats.rows == after.stats.rows
    assert before.cycles == after.cycles and before.traffic == after.traffic
    assert before.selected_checks() == after.selected_checks()
    for filters in ({}, {"layer": "conv1"}, {"step": 1}, {"query": "matmul"}):
        assert compare_runs(before, before, filters) == compare_runs(before, after, filters)
        selection = after.matching(**filters)
        export_run(after, tmp_path / "after.zip", selection)
        with ZipFile(tmp_path / "after.zip") as z:
            results = json.loads(z.read("report.json"))
            assert results["totals"] == before.stats.totals(selection)
            assert results["manifest"]["archive"]["state"] == "complete"
    assert list(history_rows([read_entry(trace)])) == [{**r, "archived": True} for r in totals]
    assert not plan_archive(tmp_path, ["trial"]).captures


def test_snapshot_verification_precedes_removal(trace, profile, tmp_path, monkeypatch):
    plan = plan_archive(tmp_path, ["trial"])

    def fail(path):
        raise ValueError("invalid snapshot")

    monkeypatch.setattr(archive, "_verify", fail)
    with pytest.raises(ValueError, match="invalid snapshot"):
        archive_runs(plan)
    assert profile.exists() and "archive" not in load(trace / "manifest.json")
    assert not (trace / archive.SNAPSHOT).exists()


def test_resume_after_interrupted_cleanup(trace, profile, tmp_path, monkeypatch):
    original = type(profile).unlink

    def fail(path, *args, **kwargs):
        if path == profile:
            raise OSError("interrupted")
        original(path, *args, **kwargs)

    with monkeypatch.context() as m:
        m.setattr(type(profile), "unlink", fail)
        with pytest.raises(OSError, match="interrupted"):
            archive_runs(plan_archive(tmp_path, ["trial"]))
    assert read_entry(trace).storage == "Cleanup pending"
    assert Run(trace).cycles[0].duration == 20
    archive_runs(plan_archive(tmp_path, ["trial"]))
    assert read_entry(trace).storage == "Archived" and not profile.exists()


def test_archive_ui_cancel_and_confirm(trace, profile, tmp_path, app):
    w = Viewer(tmp_path)
    w.show()
    app.processEvents()
    page = w.runs_page
    page.history.setCurrentIndex(page.history.findData(""))
    for accepted in (False, True):

        def answer(accept=accepted):
            dialog = QApplication.activeModalWidget()
            assert isinstance(dialog, QMessageBox)
            assert dialog.defaultButton().text() == "Cancel"
            assert "permanently" in dialog.informativeText()
            next(
                b for b in dialog.buttons() if b.text() == ("Archive" if accept else "Cancel")
            ).click()

        QTimer.singleShot(0, answer)
        archive_selection(page, [page.selected])
        if not accepted:
            assert profile.exists() and w.archive_job is None
            continue
        loop = QEventLoop()
        w.archive_job.finished.connect(loop.quit)
        QTimer.singleShot(10000, loop.quit)
        loop.exec()
        app.processEvents()
        assert w.archive_job is None and not profile.exists()
        assert page.runs.currentItem().text(8) == "Archived"
        page.kind.setCurrentIndex(page.kind.findData("full"))
        assert not page.visible
        page.kind.setCurrentIndex(page.kind.findData("archived"))
        assert page.selected.path == trace
    w.close()
