"""Capture availability is separate from capture settings and numerical success."""

from PySide6.QtCore import Qt

from tt_explorer.analysis.availability import captured_data
from tt_explorer.panes import VIEWS
from tt_explorer.window import Viewer
from tt_trace.archive import archive_runs, plan_archive
from tt_trace.artifacts import load, save


def test_coverage_and_archive(trace, profile, tmp_path):
    meta = load(trace / "manifest.json")
    meta.update(
        run_id="trial",
        noc=True,
        device_timing=True,
        events=2,
        attribution={"source": 1, "unresolved": 1},
        benchmark={
            "samples": [
                {
                    "phase": "step",
                    "step": 0,
                    "calls": 2,
                    "timed_calls": 1,
                    "traffic_calls": 1,
                    "core_calls": 1,
                },
                {
                    "phase": "forward",
                    "step": 0,
                    "calls": 1,
                    "timed_calls": 1,
                    "traffic_calls": 1,
                    "core_calls": 1,
                },
            ]
        },
        noc_coverage={"dispatches": 1, "timed": 1, "transfers": 2},
    )
    save(trace / "manifest.json", meta)
    save(
        trace / "reports/comparison.json",
        {
            "tensors": [
                {"step": 0, "phase": "forward", "tensor": "y", "pass": False},
                {"step": 1, "phase": "forward", "tensor": "y", "pass": True},
                {"step": 0, "phase": "backward", "tensor": "w.grad", "pass": True},
                {
                    "step": 1,
                    "phase": "backward",
                    "tensor": "w.grad",
                    "pass": False,
                    "reason": "missing result",
                },
            ]
        },
    )
    ir = trace / "graphs/irs"
    ir.mkdir()
    (ir / "test.mlir").write_text("module {}")
    features = captured_data(trace, meta)
    for key in (
        "Device timing",
        "NoC flows",
        "Link demand",
        "Core activity",
        "Source attribution",
        "Gradients",
    ):
        assert features[key].state == "Partial" and "1/2" in features[key].detail
    assert "2 transfers" in features["NoC flows"].detail
    for key in ("Compiler IR", "Output checks", "Memory"):
        assert features[key].state == "Available"
    archive_runs(plan_archive(tmp_path, ["trial"]))
    assert not profile.exists()
    assert captured_data(trace, load(trace / "manifest.json")) == features
    (trace / "reports/measurements.zip").unlink()
    missing = captured_data(trace, load(trace / "manifest.json"))
    assert missing["Device timing"].state == missing["NoC flows"].state == "Missing"
    assert missing["Output checks"] == features["Output checks"]


def test_legacy_coverage_and_missing_data(trace):
    meta = {**load(trace / "manifest.json"), "noc": True, "backward": "none"}
    report = trace / "reports/summary.md"
    report.write_text("- NoC records for 2/2 dispatches; 1 with complete timing\n")
    features = captured_data(trace, meta)
    assert features["Gradients"].state == "N/A"
    assert features["NoC flows"].state == "Available"
    assert features["Link demand"].state == "Partial"
    report.write_text("- NoC records for 2/2 dispatches; 0 with complete timing\n")
    assert captured_data(trace, meta)["Link demand"].state == "Missing"
    meta["noc_coverage"] = {"dispatches": 2, "timed": 2, "transfers": 0}
    meta["events"] = 2
    assert captured_data(trace, meta)["NoC flows"].state == "Missing"
    meta["noc_coverage"]["transfers"] = 1
    assert captured_data(trace, meta)["Link demand"].state == "Available"
    next((trace / "traces/noc").glob("*.json")).unlink()
    assert captured_data(trace, meta)["NoC flows"].state == "Missing"
    assert captured_data(trace, dict(meta, backend="cpu"))["NoC flows"].state == "N/A"


def test_missing_views_and_timeline_recover(trace, app):
    file = next((trace / "traces/noc").glob("*.json"))
    records = load(file)
    file.unlink()
    viewer = Viewer(trace.parents[1], trace)
    try:
        tabs = viewer.tabs
        index = list(VIEWS).index("chip")
        assert not tabs.bar.isTabEnabled(index) and "Full capture" in tabs.bar.tabToolTip(index)
        for pane in tabs.panes:
            item = pane.selector.model().item(index)
            assert not item.isEnabled() and item.toolTip() == tabs.bar.tabToolTip(index)
        series = viewer.history_panel.series
        for key in ("cycles", "noc", "transfer"):
            item = series.model().item(series.findData(key))
            assert not item.isEnabled() and item.data(Qt.ItemDataRole.ToolTipRole)
            series.toggle(item.index())
            assert series.keys == ["compute"]
        save(file, records[:-1])
        viewer.refresh(trace)
        assert tabs.bar.isTabEnabled(index) and not tabs.bar.tabToolTip(index)
        assert series.keys == ["compute", "transfer"]
        assert not series.model().item(series.findData("noc")).isEnabled()
        pane = tabs.open_view("chip")
        assert pane.navigation.mode.isEnabled()
        viewer.seek(1)
        assert not pane.navigation.mode.isEnabled()
        save(file, records)
        viewer.refresh(trace)
        assert series.model().item(series.findData("noc")).isEnabled()
        assert series.keys == ["noc", "compute", "transfer"]
    finally:
        viewer.close()
