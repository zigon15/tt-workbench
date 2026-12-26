import csv
import json
from io import StringIO
from zipfile import ZipFile

from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QFileDialog

from tt_explorer.analysis.data import Run
from tt_explorer.analysis.metrics import compute_ops
from tt_explorer.exports.performance import export_run
from tt_memory import Tensor
from tt_trace.cycles import KernelSpan


def test_performance_groups_and_coverage(trace, profile):
    run = Run(trace)
    run.tensors[0] = [
        Tensor(label, "FLOAT32", shape, shape, "L1")
        for label, shape in [("Input 0", (2, 3)), ("Input 1", (3, 4)), ("Output", (2, 4))]
    ]
    kernel = {"name": "mm", "source": "kernels/mm.cpp"}
    run.events[0]["kernel_info"] = {"compute_kernels": [kernel, kernel]}
    run.modules[0].append("conv2")
    stats = run.stats.selection([0, 1])
    first, second = stats["operations"]
    assert first["cycles"] == 20 and first["ops"] == 48
    assert first["ops_per_cycle"] == 2.4 and first["ops_per_byte"] == 0.75
    assert first["core_pct"] == 50 and first["busiest_link_bpt"] == 1.6
    assert second["ops"] == 0 and second["payload_bytes"] is None
    assert second["ops_per_byte"] is None
    assert sum(g["calls"] for g in stats["layers"]) == 2
    assert stats["kernels"][0]["event_ids"] == ["e0"]
    assert stats["totals"]["cycles"] == 90 and stats["totals"]["traffic_calls"] == 1
    assert stats["totals"]["ops_per_cycle"] == 48 / 90
    assert stats["totals"]["ops_per_byte"] == 0.75
    assert stats["totals"]["peak_live_bytes"] == 300
    filtered = run.stats.selection([1])
    assert filtered["totals"]["gap_cycles"] == 10
    assert filtered["operations"][0]["cycle_pct"] == 100
    assert filtered["totals"]["payload_bytes"] is None
    assert filtered["totals"]["ops_per_cycle"] == 0
    assert all(note["event_id"] == "e1" for note in filtered["observations"])


def test_performance_incomplete_timing(trace, profile):
    run = Run(trace)
    run.cycles[0] = KernelSpan(100, None)
    report = run.stats.selection([0, 1])
    assert report["totals"]["cycles"] == 70 and report["totals"]["timed_calls"] == 1
    assert report["operations"][0]["cycle_pct"] is None
    assert report["operations"][1]["gap_cycles"] is None
    assert report["observations"][0]["event_id"] == "e0"
    assert report["totals"]["ops_per_byte"] is None
    assert report["operations"][0]["bytes_per_tick"] == 3.2


def exported_totals(viewer, path):
    export_run(viewer.run, path, viewer.indices)
    with ZipFile(path) as archive:
        report = json.loads(archive.read("report.json"))
        (row,) = csv.DictReader(StringIO(archive.read("totals.csv").decode()))
    assert int(row["run_calls"]) == report["run_calls"] == len(viewer.run.events)
    totals = report["totals"]
    for field, value in totals.items():
        if field == "event_ids":
            assert json.loads(row[field]) == value
        else:
            assert row[field] == ("" if value is None else str(value))
    return totals


def test_timeline_summary_and_exports(trace, profile, viewer, app, tmp_path):
    events = trace / "reports/events.json"
    first, second = json.loads(events.read_text())
    shape = {"W": "1[1]", "Z": "1[1]", "Y": "12[6]", "X": "8[8]"}
    first.update(
        operation="aten.relu.default",
        input_tensors=[],
        output_tensors=[{"shape": shape, "dtype": "BFLOAT16"}],
    )
    events.write_text(json.dumps([first, second]))
    w = viewer
    w.refresh(trace)
    panel = w.history_panel.timeline_summary

    def displayed():
        return {k: v.text() for k, (_, v) in panel.fields.items() if v.isVisible()}

    # The summary includes metrics outside the chart menu's current selection.
    w.history_panel.series.select(["compute"])
    app.processEvents()
    assert w.history_panel.orientation() == Qt.Orientation.Horizontal
    assert w.history_panel.widget(1) is panel
    assert panel.height() == w.history_panel.height() and panel.y() == 0
    assert (
        panel.x() > w.history_panel.timeline_header.width() == w.history_panel.chart_scroll.width()
    )
    assert panel.scope.text() == "2 calls"
    full = exported_totals(w, tmp_path / "full.zip")
    expected = {
        "cycles": (90, "90"),
        "ops": (48, "48 Op"),
        "payload_bytes": (64, "64 B *"),
        "ops_per_byte": (0.75, "0.75 *"),
        "ops_per_cycle": (48 / 90, "0.5333"),
        "core_pct": (50, "50% *"),
        "padding_pct": (100, "100% *"),
    }
    assert {key: full[key] for key in expected} == {k: n for k, (n, _) in expected.items()}
    assert displayed() == {k: text for k, (_, text) in expected.items()}
    assert "1 of 2 calls" in panel.fields["ops_per_byte"][1].toolTip()
    assert full["intensity_calls"] == full["core_calls"] == 1
    assert full["throughput_calls"] == 2
    w.seek(1)
    w.history_panel.steps_button.click()
    assert displayed()["cycles"] == "90"
    w.search.setText("copy")
    assert panel.scope.text() == "1 / 2 calls"
    filtered = exported_totals(w, tmp_path / "filtered.zip")
    assert filtered["event_ids"] == ["e1"]
    assert filtered["cycles"] == 70 and displayed()["cycles"] == "70"
    assert filtered["ops"] == 0 and displayed()["ops"] == "0 Op"
    assert filtered["ops_per_cycle"] == 0 and displayed()["ops_per_cycle"] == "0"
    for key in ("ops_per_byte", "payload_bytes", "core_pct", "padding_pct"):
        assert filtered[key] is None and displayed()[key] == "—"
    w.search.setText("relu")
    assert displayed()["ops_per_byte"] == "0.75" and displayed()["ops_per_cycle"] == "2.4"
    w.search.setText("no matches")
    assert panel.scope.text() == "0 / 2 calls" and set(displayed().values()) == {"—"}


def test_timeline_summary_cpu(trace, viewer, tmp_path):
    manifest = trace / "manifest.json"
    manifest.write_text(json.dumps(dict(json.loads(manifest.read_text()), backend="cpu")))
    next((trace / "traces/noc").glob("*.json")).unlink()
    events = trace / "reports/events.json"
    first, second = json.loads(events.read_text())
    first.update(
        host_ns=1_000_000, operation="aten.relu.default", result={"shape": [4], "dtype": "FLOAT32"}
    )
    second.update(host_ns=500_000)
    events.write_text(json.dumps([first, second]))
    viewer.refresh(trace)
    fields = viewer.history_panel.timeline_summary.fields
    assert {k: v.text() for k, (_, v) in fields.items() if v.isVisible()} == {
        "ops": "4 Op",
        "host_ns": "1.5 ms",
        "logical_bytes": "16 B *",
    }
    totals = exported_totals(viewer, tmp_path / "cpu.zip")
    assert totals["host_ns"] == 1_500_000 and totals["logical_bytes"] == 16 and totals["ops"] == 4


def test_performance_pane_and_export(profile, viewer, app, tmp_path, monkeypatch):
    w = viewer
    w.tabs.arrange("columns")
    w.tabs.choose(0, "performance")
    p = w.tabs.visible("performance")[0]
    assert p.report["totals"]["cycles"] == 90
    assert p.table.topLevelItem(0).text(2) == "70"
    assert "PERFORMANCE" in w.inspector.info.toPlainText()
    p.mode.setCurrentIndex(p.mode.findData("steps"))
    p.table.sortItems(2, Qt.SortOrder.AscendingOrder)
    assert p.table.topLevelItem(0).text(2) == "20"
    item = p.table.topLevelItem(1)
    item.setExpanded(True)
    app.processEvents()
    cell = p.table.visualItemRect(item.child(0))
    QTest.mouseClick(
        p.table.viewport(),
        Qt.MouseButton.LeftButton,
        pos=QPoint(cell.left() + 24, cell.center().y()),
    )
    assert w.operations_panel.ops.currentRow() == 1
    assert "10 cycles" in w.inspector.info.toPlainText()
    for metric, expected in {
        "cycles": [20, 70],
        "gap_cycles": [None, 10],
        "ops_per_cycle": [None, 0],
        "ops_per_byte": [None, None],
        "padding_pct": [1500, None],
        "live_bytes": [300, 100],
        "busiest_link_bpt": [1.6, None],
    }.items():
        w.history_panel.series.select([metric])
        assert w.history_panel.timeline.values == expected
    w.search.setText("copy")
    assert p.report["totals"]["calls"] == 1 and p.table.topLevelItemCount() == 1
    assert w.selection.row == 0 and w.selection.index == 1
    assert w.selection.event["id"] == p.current == "e1"
    destination = tmp_path / "from-ui.zip"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *_: (str(destination), ""))
    p.filtered.trigger()
    w.search.clear()
    assert w.export_job.wait(5000)
    app.processEvents()
    assert w.export_job is None
    with ZipFile(destination) as archive:
        assert json.loads(archive.read("report.json"))["totals"]["event_ids"] == ["e1"]
    w.search.setText("no matches")
    assert not p.filtered.isEnabled() and p.table.topLevelItemCount() == 0
    assert w.selection.index is None and w.selection.event is None


def test_compute_ops():
    def tensor(label, *shape):
        return Tensor(label, "BFLOAT16", shape, shape, "CPU")

    a = tensor("Input 0", 1, 1, 32, 64)
    b = tensor("Input 1", 1, 1, 32, 64)
    c = tensor("Output 0", 1, 1, 32, 32)
    event = {"operation": "MatmulDeviceOperation"}
    assert compute_ops(event, [a, b, c]) is None
    event["attributes"] = {"transpose_b": "true"}
    assert compute_ops(event, [a, b, c]) == 131072
    x = tensor("Input 0", 1, 32, 8, 8)
    weight = tensor("Input 1", 32, 32, 1, 1)
    y = tensor("Output", 1, 32, 8, 8)
    assert compute_ops({"operation": "aten.convolution.default"}, [x, weight, y]) == 131072
    stem = {
        "operation": "Conv2dDeviceOperation",
        "attributes": {"groups": "1", "output_channels": "64"},
    }
    packed = [
        tensor("Input 0", 1, 1, 2728, 8),
        tensor("Input 1", 1, 1, 147, 64),
        tensor("Output 0", 1, 1, 256, 64),
    ]
    assert compute_ops(stem, packed) == 2 * 16 * 16 * 64 * 7 * 7 * 3
    stem["attributes"]["groups"] = "2"
    assert compute_ops(stem, packed) is None
    gradients = [x, x, weight, y, tensor("Output 1", 32, 32, 1, 1)]
    assert compute_ops({"operation": "aten.convolution_backward.default"}, gradients) == 262144
    assert compute_ops({"operation": "aten.relu.default"}, [x, y]) == 2048
    assert compute_ops({"operation": "unknown"}, [x, y]) is None
