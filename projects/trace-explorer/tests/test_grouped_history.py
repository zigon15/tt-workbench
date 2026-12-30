import csv
import json
from io import StringIO
from zipfile import ZipFile

from PySide6.QtCore import QSettings, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QMenu

from tt_explorer.analysis.history import catalogue, read_entry
from tt_explorer.analysis.trends import series
from tt_explorer.exports.history import export_history
from tt_explorer.runs.menu import run_menu
from tt_explorer.runs.store import classify
from tt_explorer.ui.style import ERROR, TEAL
from tt_explorer.window import Viewer
from tt_trace.artifacts import save
from tt_trace.ranking import TOLERANCES


def record(root, name, cycles, purpose="benchmark", revision="a", **kwargs):
    folder = root / "single" / name
    folder.mkdir(parents=True)
    stats = {"median": cycles, "min": cycles, "max": cycles, "steps": 1, "covered": 1}
    meta = {
        "format": 2,
        "run_id": name,
        "experiment": "tiny_mlp",
        "backend": "ttsim",
        "precision": "bfloat16",
        "tolerances": TOLERANCES["bfloat16"],
        "status": "completed",
        "numeric_pass": True,
        "measured_steps": 1,
        "steps": 1,
        "device_timing": True,
        "backward": "none",
        "fallbacks": [],
        "fixture_sha256": "fixture",
        "model_sha256": "model",
        "optimizations": {"optimization_level": 1},
        "provenance": {
            "purpose": purpose,
            "build_id": "b",
            "repositories": {
                "workbench": {"commit": revision * 40},
                "tt-metal": {"commit": "b" * 40},
            },
        },
        "benchmark": {"summary": {"step": {"span_cycles": stats, "cycles": stats}}},
    }
    save(folder / "manifest.json", {**meta, **kwargs})
    return folder


def test_group_boundaries_and_exports(tmp_path):
    record(tmp_path, "a", 100)
    record(tmp_path, "b", 110)
    record(tmp_path, "c", 110, revision="d")
    record(tmp_path, "d", 110, size=64)
    record(tmp_path, "e", 110, optimizations={"optimization_level": 2})
    record(tmp_path, "f", 110, backward="native", training_quality="pass")
    record(tmp_path, "g", 110, numeric_pass=False)
    record(tmp_path, "h", 110, measured_steps=2)
    record(tmp_path, "i", 110, frontend="crank", execution="compiled")
    entries = list(catalogue(tmp_path))
    assert len(series(entries, "tiny_mlp", "step", "cycles", False)) == 9
    for selection in (entries, entries[:-1]):
        points = series(selection, "tiny_mlp", "step", "cycles")
        assert len(points) == 8
        assert points[0].value == (105 if selection == entries else 110)
        assert points[5].reasons and points[6].reasons
        archive = tmp_path / "history.zip"
        export_history(selection, archive)
        with ZipFile(archive) as data:
            for rows in (
                json.loads(data.read("history.json"))["metrics"],
                csv.DictReader(StringIO(data.read("history.csv").decode())),
            ):
                rows = [r for r in rows if r["metric"] == "cycles" and r["phase"] == "step"]
                assert len(rows) == len(selection)
                assert rows[-1]["group_id"] == points[0].group_id
                assert float(rows[-1]["group_median"]) == points[0].value
                assert int(rows[-1]["group_count"]) == len(points[0].entries)
                assert float(rows[-1]["group_max"]) == 110
                assert not next(r for r in rows if r["run"] == "g")["group_median"]


def test_history_scope_selection_and_group_members(tmp_path):
    app = QApplication.instance() or QApplication(["test", "-platform", "offscreen"])
    (tmp_path / ".tt-workbench").write_text("main\nbench\ncandidate\n")
    runs = tmp_path / "output/runs"
    experiment = record(tmp_path / "output/experiments", "c", 90, "candidate")
    record(runs, "a", 100)
    record(runs, "b", 110)
    record(runs, "0", 500, backward="native", training_quality="pass")
    settings = QSettings(str(tmp_path / "viewer.ini"), QSettings.Format.IniFormat)
    viewer = Viewer(runs, settings=settings)
    viewer.show()
    app.processEvents()
    page = viewer.runs_page
    assert len(page.visible) == 3 and len(page.entries) == 4
    chart = page.trend
    assert len(chart.points) == 1
    assert chart.revision(0) == "aaaaaaaa ×2"
    assert "100–110" in chart.details(0)
    QTest.mouseClick(chart, Qt.MouseButton.LeftButton, pos=chart.locations[0].toPoint())
    menu = QApplication.activePopupWidget()
    assert isinstance(menu, QMenu)
    menu.actions()[0].trigger()
    menu.close()
    assert page.selected.path.name == "a"
    page.grouping.setCurrentIndex(1)
    assert len(chart.points) == 2  # Individual mode still isolates training from inference.
    page.history.setCurrentIndex(page.history.findData("experiments"))
    assert page.selected.path == experiment and len(page.visible) == 1
    assert settings.value("runs/history") == "experiments"
    before = (experiment / "manifest.json").read_bytes()
    classify(runs, page.selected, "benchmark")
    assert read_entry(experiment).purpose == "benchmark"
    classify(runs, read_entry(experiment), None)
    assert read_entry(experiment).purpose == "candidate"
    assert (experiment / "manifest.json").read_bytes() == before
    viewer.close()


def test_legacy_tier_from_campaign(tmp_path):
    path = record(tmp_path, "old", 100, provenance={"campaign_id": "historical"})
    assert read_entry(path).purpose == "diagnostic"
    campaign = tmp_path / "campaigns/historical"
    campaign.mkdir(parents=True)
    save(campaign / "campaign.json", {"id": "historical", "tier": "full"})
    assert read_entry(path).purpose == "benchmark"


def test_verification_does_not_replace_performance_history(tmp_path):
    app = QApplication.instance() or QApplication(["test", "-platform", "offscreen"])
    settings = QSettings(str(tmp_path / "settings.ini"), QSettings.Format.IniFormat)
    check = record(tmp_path, "check", 42, "verification")
    record(tmp_path, "probe", 40, "diagnostic")
    record(tmp_path, "trial", 38, "candidate")
    viewer = Viewer(tmp_path, settings=settings)
    viewer.show()
    app.processEvents()
    page = viewer.runs_page
    assert page.history.currentText() == "Performance (0)"
    assert not page.visible and "No performance runs" in page.title.text()
    page.reload(check)
    assert page.selected.path == check
    assert page.history.currentText() == "Verification (1)"
    page.reload()
    assert page.history.currentText() == "Performance (0)"
    first = record(tmp_path, "perf", 34)
    other = record(tmp_path, "another", 33, experiment="other")
    page.reload(keep_filters=True)
    assert page.history.currentText() == "Performance (2)"
    page.model_filter.setCurrentIndex(page.model_filter.findData("other"))
    assert [e.path for e in page.visible] == [other]
    page.model_filter.setCurrentIndex(0)
    menu = run_menu(page, page.visible)
    sub = next(a.menu() for a in menu.actions() if a.text() == "Classify history")
    next(a for a in sub.actions() if a.text() == "Verification").trigger()
    assert not page.visible
    assert read_entry(first).purpose == read_entry(other).purpose == "verification"
    assert page.history.itemText(page.history.findData("verification")) == "Verification (3)"
    assert page.history.itemText(page.history.findData("")) == "All runs (5)"
    viewer.close()


def test_commit_deltas_follow_chart_filters_and_pinned_baseline(tmp_path):
    app = QApplication.instance() or QApplication(["test", "-platform", "offscreen"])
    pinned = record(tmp_path, "a", 100, revision="a")
    record(tmp_path, "b", 90, revision="b")
    record(tmp_path, "c", 70, revision="b")
    record(tmp_path, "d", 10, revision="c", numeric_pass=False)
    record(tmp_path, "e", 200, revision="d", optimizations={"optimization_level": 2})
    record(tmp_path, "f", 88, revision="e")
    viewer = Viewer(tmp_path)
    viewer.show()
    app.processEvents()
    page = viewer.runs_page
    page.pin_baseline(pinned.name)
    chart = page.trend
    assert len(chart.points) == 4
    assert [p.value for p in chart.groups] == [100, 80, 10, 88]
    assert chart.point_color(1) == TEAL and chart.point_color(3) == ERROR
    assert chart.groups[2].reasons and not chart.groups[2].previous_group
    assert "Previous bbbbbbbb" in chart.details(3)
    assert "Baseline · 100 cycles · -12.00%" in chart.details(3)
    assert page.runs.currentItem().text(11) == "+10.00%"
    assert page.runs.currentItem().text(12) == "-12.00%"
    assert page.runs.topLevelItem(3).text(13) == "70 – 90"
    for filtered in (False, True):
        if filtered:
            page.search.setText("e" * 20)
            assert len(page.visible) == 1
            assert page.runs.currentItem().text(11) == "—"
        path = tmp_path / "history.zip"
        export_history(page.visible, path, page.baseline_entry())
        with ZipFile(path) as archive:
            for data in (
                json.loads(archive.read("history.json"))["metrics"],
                csv.DictReader(StringIO(archive.read("history.csv").decode())),
            ):
                rows = {
                    r["run"]: r for r in data if r["phase"] == "step" and r["metric"] == "cycles"
                }
                assert float(rows["f"]["history_baseline_change_pct"]) == -12
                if filtered:
                    assert not rows["f"]["previous_change_pct"]
                else:
                    assert float(rows["f"]["previous_change_pct"]) == 10
                    assert rows["f"]["previous_revision"] == "b" * 40
                    assert rows["f"]["previous_group"] == rows["b"]["group_id"]
                    assert float(rows["b"]["previous_change_pct"]) == -20
                    assert not rows["d"]["previous_change_pct"]
                    assert not rows["e"]["history_baseline_change_pct"]
                    assert not rows["e"]["change_pct"]
    viewer.close()
