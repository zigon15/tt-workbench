"""Capture availability is separate from capture settings and numerical success."""

import json
import os
from pathlib import Path

import pytest
from PySide6.QtCore import Qt, QThreadPool

from tt_explorer.analysis.availability import captured_data
from tt_explorer.panes import VIEWS
from tt_explorer.runs.availability import CapturedData
from tt_explorer.window import Viewer
from tt_trace.archive import archive_runs, plan_archive
from tt_trace.artifacts import load, save
from tt_trace.noc import residency_totals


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
    for key in ("Compiler IR", "Output checks", "Memory allocations"):
        assert features[key].state == "Available"
    assert features["Memory occupancy"].state == features["Data residency"].state == "Missing"
    assert "0/2 transfers" in features["Data residency"].detail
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


def test_distinct_memory_indicators_and_legacy_archive(trace, profile, tmp_path):
    from profiler.report import write_traffic

    meta = dict(load(trace / "manifest.json"), run_id="trial", mock_meshes=[2])
    save(trace / "manifest.json", meta)
    (trace / "traces/allocations.csv").unlink()
    banks = trace / "traces/metal/memory.jsonl"
    row = {
        "version": 1,
        "mesh": 1,
        "device": 0,
        "dispatch_id": 11,
        "l1": [[1, 1, 128, 64, 0], [2, 1, 0, 0, 0]],
        "dram": [[0, 0, 1024]],
    }
    banks.write_text(json.dumps(dict(row, mesh=2)) + "\n")
    assert captured_data(trace, meta)["Memory occupancy"].state == "Missing"
    with banks.open("a") as stream:
        stream.write(json.dumps(row) + "\n")
    partial = captured_data(trace, meta)
    assert partial["Memory allocations"].state == "Missing"
    assert partial["Memory occupancy"].state == "Partial"
    assert "1/2" in partial["Memory occupancy"].detail
    assert partial["Data residency"].state == "Missing"
    with banks.open("a") as stream:
        stream.write(json.dumps(dict(row, dispatch_id=12)) + "\n")
    file = next((trace / "traces/noc").glob("*.json"))
    records = load(file)
    records[1].update(local_addr=0, remote_addr=1024, address_format="local_remote_v1")
    save(file, records)
    features = captured_data(trace, meta)
    assert features["Memory occupancy"].state == "Available"
    assert features["Data residency"].state == "Partial"
    assert "1/2 transfers" in features["Data residency"].detail
    records[2].update(local_addr=32, remote_addr=2048, address_format="local_remote_v1")
    save(file, records)
    cb_file = file.with_name("noc_trace_dev0_ID12.json")
    markers = [
        {
            "src_device_id": 0,
            "run_host_id": 12,
            "sx": 1,
            "sy": 1,
            "proc": "TRISC_0",
            "timestamp": 50 + i,
            "cb_event": kind,
            "bytes": 32,
            "address": 32,
            "cb_index": 0,
        }
        for i, kind in enumerate(("reserve", "push", "pop"))
    ]
    save(cb_file, markers[:2])
    assert captured_data(trace, meta)["Data residency"].state == "Partial"
    save(cb_file, markers)
    features = captured_data(trace, meta)
    result = features["Data residency"]
    assert result.state == "Available"
    assert "2/2 transfers" in result.detail and "reserve 1 · push 1 · pop 1" in result.detail

    events = load(trace / "reports/events.json")
    traffic = write_traffic(trace, events)
    counts = residency_totals((r["residency"] for r in traffic), events)
    saved = dict(meta, residency_coverage=counts)
    assert captured_data(trace, saved, quick=True)["Data residency"] == result
    archive_runs(plan_archive(tmp_path, ["trial"]))
    archived = load(trace / "manifest.json")
    assert captured_data(trace, archived)["Data residency"] == result
    assert captured_data(trace, archived)["Memory occupancy"] == features["Memory occupancy"]
    (trace / "reports/measurements.zip").unlink()
    archived["residency_coverage"] = counts
    assert captured_data(trace, archived)["Data residency"].state == "Missing"


def test_background_indicators_follow_selected_model(trace, app):
    widget = CapturedData()
    meta = load(trace / "manifest.json")
    try:
        widget.display(trace, meta)
        check = widget.check
        widget.delay.stop()
        widget.start_check()
        assert QThreadPool.globalInstance().waitForDone(5000)
        app.processEvents()
        assert widget.check is None
        labels = widget.labels
        assert "✓" in labels["Memory allocations"].text()
        assert "✕" in labels["Memory occupancy"].text()
        assert "✕" in labels["Data residency"].text()
        assert "0/2 transfers" in labels["Data residency"].toolTip()
        widget.display(trace, dict(meta, backend="cpu"))
        widget.checked(check, captured_data(trace, meta))
        for name in ("Memory occupancy", "Data residency"):
            assert labels[name].accessibleName() == f"{name}: N/A"
    finally:
        widget.close()


@pytest.mark.parametrize(
    "variable,expected",
    [("TEST_LEGACY_CAPTURE", "Missing"), ("TEST_RESIDENCY_CAPTURE", "Available")],
)
def test_saved_memory_indicators(variable, expected, app, tmp_path):
    if not os.getenv(variable):
        pytest.skip("Requires an existing memory or legacy capture")
    path = Path(os.environ[variable]).resolve()
    widget = CapturedData()
    widget.resize(930, 100)
    try:
        widget.display(path, load(path / "manifest.json"))
        if widget.check:
            widget.delay.stop()
            widget.start_check()
            assert QThreadPool.globalInstance().waitForDone(30000)
            app.processEvents()
        assert widget.check is None
        for name in ("Memory allocations", "Memory occupancy", "Data residency"):
            label = widget.labels[name]
            print(label.toolTip())
            state = "Available" if name == "Memory allocations" else expected
            assert label.accessibleName() == f"{name}: {state}"
        assert widget.grab().save(str(tmp_path / "captured.png"))
    finally:
        widget.close()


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
