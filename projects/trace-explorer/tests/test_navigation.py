import gc
import json
import weakref
from shutil import copytree

from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QFileDialog

from tt_explorer import command as cli
from tt_explorer.analysis.data import Document, Run
from tt_explorer.ui.style import AMBER, ERROR, SUB, TEAL
from tt_explorer.window import Viewer
from tt_memory import allocations, tensor_rows


def test_replay_memory_and_legacy_tensor_metadata(trace):
    run = Run(trace)
    assert run.volume(0) == 4096 and run.volume(0, True) == 65536
    assert run.volume(1) is None
    assert run.tensors[0][0].shape == (1, 32, 8, 8)
    assert run.matching(phase="backward", layer="unresolved") == [1]
    assert run.matching(layer="conv1", query="matmul") == [0]
    assert "input_tensors" not in json.loads((trace / "reports/events.json").read_text())[0]
    pool = run.pools["Device 1 DRAM"]
    assert (pool.peak, pool.live(0), pool.live(25), pool.live(30)) == (300, 0, 300, 100)
    assert [b.address for b in pool.active(30)] == [2]
    assert allocations(trace / "missing.csv") == {}
    assert not list(tensor_rows("x", {"shape": {"X": "bad"}}))
    assert Document("escape", "../secret.py").read(trace).startswith("Source unavailable")


def test_capture_releases_hidden_trace_views(trace, app):
    window = Viewer(trace.parents[1], trace)
    window.show()
    for key in ("path", "graph", "source", "performance", "checks", "chip"):
        window.tabs.open_view(key)
    app.processEvents()
    previous = weakref.ref(window.run)
    window.show_capture({"experiment": "cnn", "backend": "ttsim"})
    app.processEvents()
    gc.collect()
    assert previous() is None
    assert not window.animate.isActive()
    assert not window.vertical.isVisible()
    assert window.profile.progress.logs.isVisible()
    window.profile.progress.finish(1, "worker failed")
    window.select_run(trace)
    app.processEvents()
    assert window.run.path == trace and window.vertical.isVisible()
    assert window.active_chip.chip_map.group is not None
    window.close()


def test_empty_store_and_cli(tmp_path, app, trace, monkeypatch):
    w = Viewer(tmp_path / "empty")
    assert not w.indices and w.runs_page.title.text() == "Start your first profile"
    assert w.trace_header.isHidden() and w.status.isHidden()
    assert not w.check_button.isEnabled()
    w.select_run(tmp_path / "missing")
    assert "Cannot load run" in w.status.text() and not w.status.isHidden()
    w.select_run(trace)
    assert w.status.isHidden()
    assert not w.check_button.isEnabled() and "No numerical checks" in w.check_button.toolTip()
    w.close()
    selected = []
    monkeypatch.setattr(
        "tt_explorer.window.launch",
        lambda output, path, **kwargs: selected.append((path, kwargs)) or 0,
    )
    assert cli.main(["trial", "--output", str(tmp_path), "--step", "0", "--view", "chip"]) == 0
    assert (
        selected[0][0] == trace and selected[0][1]["step"] == 0 and selected[0][1]["view"] == "chip"
    )


def test_run_status_tracks_open_capture_and_links_to_checks(viewer, trace, app):
    button = viewer.check_button
    assert button.text() == "No checks" and SUB in button.styleSheet()
    assert not button.icon().isNull()
    manifest = trace / "manifest.json"
    meta = json.loads(manifest.read_text())
    meta["precision"] = "bfloat16"
    manifest.write_text(json.dumps(meta))
    comparison = trace / "reports/comparison.json"
    rows = [
        {"step": 0, "tensor": "y", "pass": True},
        {"step": 1, "tensor": "x.grad", "pass": True},
    ]
    comparison.write_text(json.dumps({"tensors": rows}))
    viewer.select_run(trace)
    assert button.text() == "2/2 checks passed" and TEAL in button.styleSheet()

    rows[1].update({"pass": False, "max_abs": 0.25, "relative_l2": 0.04})
    comparison.write_text(json.dumps({"tensors": rows}))
    viewer.select_run(trace)
    assert button.text() == "1/2 checks passed" and AMBER in button.styleSheet()
    assert "step 1 · x.grad" in button.toolTip()
    assert "Max absolute error: 0.25" in button.toolTip()
    assert "Relative L2: 0.04" in button.toolTip()
    QTest.mouseClick(button, Qt.MouseButton.LeftButton)
    app.processEvents()
    assert viewer.tabs.visible("checks")[0].checks.rowCount() == 2

    rows[1] = {"step": 1, "tensor": "x.grad", "pass": False, "reason": "missing result"}
    comparison.write_text(json.dumps({"tensors": rows}))
    viewer.select_run(trace)
    assert "missing result" in button.toolTip()
    assert "Max absolute error" not in button.toolTip()

    meta.update(status="failed", error="Compiler rejected <shape>")
    manifest.write_text(json.dumps(meta))
    viewer.select_run(trace)
    assert button.text() == "Run failed" and ERROR in button.styleSheet()
    assert "Compiler rejected &lt;shape&gt;" in button.toolTip()
    assert "missing result" not in button.toolTip()
    assert button.accessibleDescription() == meta["error"]

    meta.update(cancelled=True, error="Capture cancelled")
    manifest.write_text(json.dumps(meta))
    viewer.select_run(trace)
    assert button.text() == "Cancelled" and SUB in button.styleSheet()
    assert "Compiler rejected" not in button.toolTip()
    viewer.select_run(None)
    assert button.text() == "No checks" and not button.isEnabled()
    assert "cancelled" not in button.toolTip()


def test_runs_button_folder_picker_and_shortcuts(viewer, trace, app, monkeypatch):
    w = viewer
    page = w.runs_page
    modes = []
    monkeypatch.setattr(w.profile, "configure", modes.append)
    QTest.keyClick(w, Qt.Key.Key_N, Qt.KeyboardModifier.ControlModifier)
    assert modes == ["new"]
    assert w.project.text() == "cnn / trial"
    assert "Performance (default)" in w.project_name(trace, {**w.run.meta, "tt_mode": "default"})
    assert "Diagnostics (metadata)" in w.project_name(
        trace, {**w.run.meta, "profile": {"tt_mode": "metadata"}}
    )
    assert w.badge.x() == w.project.x() + w.project.full_width + w.run_controls.layout().spacing()
    w.runs_button.click()
    app.processEvents()
    assert page.isVisible() and w.trace_header.isHidden()
    assert page.selected.path == trace and page.runs.topLevelItemCount() == 1
    page.new_run.click()
    QTest.keyClick(w, Qt.Key.Key_N, Qt.KeyboardModifier.ControlModifier)
    assert modes == ["new"] * 3

    other = copytree(trace, trace.with_name("second"))
    manifest = other / "manifest.json"
    name = "Long project name " * 12
    meta = json.loads(manifest.read_text())
    meta.update(profile={"name": name}, precision="bfloat16")
    manifest.write_text(json.dumps(meta))
    page.refresh_button.click()
    assert page.selected.path == trace and page.runs.topLevelItemCount() == 2
    folders = iter((str(other), str(trace), str(other)))
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *a: next(folders))
    page.open_folder.click()
    app.processEvents()
    assert w.run.path == other and w.trace_header.isVisible()
    assert w.project.toolTip().startswith(f"{name} / second")
    assert w.project.text().endswith("…")
    assert w.badge.text() == "TT-Sim   ·   BF16"
    QTest.keyClick(w, Qt.Key.Key_O, Qt.KeyboardModifier.ControlModifier)
    assert w.run.path == trace
    w.runs_button.click()
    QTest.keyClick(w, Qt.Key.Key_O, Qt.KeyboardModifier.ControlModifier)
    assert w.run.path == other


def test_trace_title_comparison_keeps_filters(viewer, monkeypatch):
    viewer.step.setCurrentIndex(1)
    viewer.search.setText("Matmul")
    filters = []
    monkeypatch.setattr(
        viewer, "compare_operations", lambda: filters.append(viewer.selection.filters)
    )
    actions = {a.text(): a for a in viewer.project.actions()}
    actions["Compare operations…"].trigger()
    assert filters[0]["step"] == 0 and filters[0]["query"] == "Matmul"
