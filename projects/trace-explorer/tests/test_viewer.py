import csv
import gc
import json
import weakref
from io import StringIO
from itertools import pairwise
from shutil import copytree
from zipfile import ZipFile

import pytest
from PySide6.QtCore import QEvent, QPoint, QPointF, QSettings, QSize, Qt
from PySide6.QtGui import QHelpEvent, QImage, QWheelEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QComboBox, QFileDialog, QLabel, QToolButton, QToolTip

from tt_explorer import command as cli
from tt_explorer.chip import rate_text
from tt_explorer.controls import combo
from tt_explorer.data import Document, Run
from tt_explorer.export import export_run
from tt_explorer.flows import Routes
from tt_explorer.heatmap import BORDER, PITCH, compare_field, heat_field
from tt_explorer.links import hit_link, lane_segments, pulse_position
from tt_explorer.map_controls import ARROWS, HEAT, MapControls
from tt_explorer.metrics import compute_ops
from tt_explorer.op_path import PathCard, path_rows
from tt_explorer.style import AMBER, ERROR, NETWORKS, SUB, TEAL
from tt_explorer.window import Viewer
from tt_memory import Tensor, allocations, tensor_rows
from tt_topology import Link, payload_route
from tt_trace.cycles import KernelSpan
from tt_trace.noc import Traffic, Transfer, summarize
from tt_trace.traffic import (
    METRICS,
    NOC_TILE_METRICS,
    TILE_METRICS,
    distance,
    group_flows,
    measure,
)


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication(["tt-profile", "-platform", "offscreen"])


@pytest.fixture
def trace(tmp_path):
    path = tmp_path / "cnn/trial"
    for name in ("graphs", "reports", "traces/noc", "inputs"):
        (path / name).mkdir(parents=True)

    def write(name, data):
        (path / name).write_text(json.dumps(data))

    write(
        "manifest.json",
        {"format": 1, "backend": "ttsim", "experiment": "cnn", "steps": 2, "status": "completed"},
    )
    (path / "inputs/soc_descriptor.yaml").write_text("""
arch_name: BLACKHOLE
grid: {x_size: 3, y_size: 2}
functional_workers: [1-1, 2-1]
dram: [[0-0, 0-1]]
dram_views: [{channel: 0, worker_endpoint: [0, 1]}]
worker_l1_size: 1572864
dram_bank_size: 4278190080
""")
    (path / "inputs/cnn.py").write_text("x = self.conv1(x)\n")
    node = {
        "id": "tt_forward:mm",
        "name": "mm",
        "op": "call_function",
        "inputs": [],
        "module": "conv1",
        "target": "aten.mm.default",
        "fx": None,
        "source": 'File "cnn.py", line 1',
    }
    write("graphs/tt_forward.json", {"nodes": [node]})
    write(
        "reports/associations.json",
        [
            {
                "event_id": "e0",
                "node_id": node["id"],
                "module": "conv1",
                "fx_id": None,
                "forward": None,
                "role": None,
            }
        ],
    )
    write(
        "reports/events.json",
        [
            {
                "id": "e0",
                "step": 0,
                "phase": "forward",
                "dispatch_id": 11,
                "device": 0,
                "operation": "MatmulDeviceOperation",
                "attribution": "source",
                "tracy_ns": 25,
                "program_cache_hit": False,
            },
            {
                "id": "e1",
                "step": 1,
                "phase": "backward",
                "dispatch_id": 12,
                "device": 0,
                "operation": "Copy",
                "attribution": "unresolved",
                "tracy_ns": 40,
                "reason": "unknown location",
            },
        ],
    )
    tensor = {
        "shape": {"W": "1[1]", "Z": "32[32]", "Y": "32[8]", "X": "32[8]"},
        "dtype": "BFLOAT16",
    }
    raw = {"global_call_count": 11, "op_hash": 3, "device_id": 0, "input_tensors": [tensor]}
    (path / "traces/messages.csv").write_text(
        'MessageName;total_ns\n`TT_DNN_DEVICE_OP: "Matmul", 3, 0, false, 11 ->\n'
        + json.dumps(raw)
        + "`;25\n"
    )
    (path / "traces/allocations.csv").write_text(
        "pool,address,bytes,alloc_ns,free_ns\nDevice 1 DRAM,1,200,5,30\n"
        "Device 1 DRAM,2,100,10,-1\nDevice 1 L1,3,64,15,23\n"
    )
    base = {
        "src_device_id": 0,
        "run_host_id": 11,
        "sx": 1,
        "sy": 1,
        "proc": "NCRISC",
        "num_bytes": 32,
    }
    write(
        "traces/noc/noc_trace_dev0_Matmul_ID11.json",
        [
            dict(base, zone="NCRISC-KERNEL", zone_phase="ZONE_START", timestamp=5),
            dict(base, noc="NOC_1", type="WRITE_", dx=0, dy=1, timestamp=20),
            dict(base, noc="NOC_0", type="READ", dx=0, dy=0, timestamp=10),
            dict(base, noc="NOC_0", type="READ", dx=0, dy=1, timestamp=10, run_host_id=99),
            dict(base, zone="NCRISC-KERNEL", zone_phase="ZONE_END", timestamp=25),
        ],
    )
    return path


def test_older_mock_dispatches_excluded_from_view_and_exports(trace, tmp_path):
    (trace / "logs").mkdir()
    (trace / "logs/worker.log").write_text(
        "Skipping host-side CQ initialization for mock devices\n"
        "Disabling and clearing program cache on MeshDevice 9\n"
        "Skipping fabric teardown for mock/emule devices\n"
        "critical | TT_FATAL: terminal error\n"
    )
    manifest = trace / "manifest.json"
    meta = json.loads(manifest.read_text())
    meta.update(status="failed", error="TT_FATAL: early error", events=3)
    manifest.write_text(json.dumps(meta))
    path = trace / "reports/events.json"
    events = json.loads(path.read_text())
    mock = dict(events[0], id="mock", dispatch_id=1)
    mock["input_tensors"] = [{"storage_type": {"device_id": 9}}]
    path.write_text(json.dumps([mock, *events]))
    with (trace / "traces/allocations.csv").open("a") as stream:
        stream.write("Device 9 L1,4,1000,1,-1\n")
    run = Run(trace)
    assert run.meta["error"] == "TT_FATAL: terminal error"
    assert run.meta["events"] == 2 and run.meta["mock_dispatches"] == 1
    assert [e["id"] for e in run.events] == ["e0", "e1"]
    assert "Device 9 L1" not in run.pools
    assert json.loads(manifest.read_text()) == meta
    assert len(json.loads(path.read_text())) == 3
    for indices, ids in [(None, ["e0", "e1"]), (run.matching(layer="conv1"), ["e0"])]:
        export_run(run, tmp_path / "test.zip", indices)
        with ZipFile(tmp_path / "test.zip") as archive:
            report = json.loads(archive.read("report.json"))
            assert report["run_calls"] == 2
            assert report["totals"]["event_ids"] == ids
            assert report["manifest"]["mock_dispatches"] == 1
            rows = csv.DictReader(StringIO(archive.read("operations.csv").decode()))
            assert [row["event_id"] for row in rows] == ids
            assert b"Device 9 L1" not in archive.read("memory.csv")
            assert b"terminal error" in archive.read("summary.md")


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


def test_history_reuses_measured_links(trace, monkeypatch):
    run = Run(trace)
    stats = run.stats
    stats.map_maxima(range(len(run.events)))
    expected = summarize(trace, run.events)[0]["modeled_links"]
    stats._full_map.cache_clear()
    monkeypatch.setattr(stats, "chip_metrics", lambda *a: pytest.fail("remeasured dispatch"))
    for row in expected:
        link = Link(row["noc"], row["from"], row["to"])
        assert stats.link_history(0, link) == {0: row["bytes"]}
        assert stats.link_history(1, link) == {}


def test_traffic_links_by_device_and_call(trace):
    run = Run(trace)
    assert run.chip.captured and run.chip.bank[(0, 1)] == 0
    assert run.chip.endpoints[0, 1] == (0, 1)
    assert len(run.traffic) == 1
    r, w = run.traffic[0, 11].transfers
    assert list(r.edges()) == [((0, 0), (1, 1))]
    assert list(w.edges()) == [((1, 1), (0, 1))]
    assert run.events[0]["recorded_cores"] == 1
    assert "recorded_cores" not in run.events[1]
    row = {"sx": 1, "sy": 1, "proc": "BRISC", "noc": "NOC_0", "timestamp": 2, "num_bytes": 16}
    multicast = Transfer.parse(
        dict(
            row,
            type="WRITE_MULTICAST",
            mcast_start_x=2,
            mcast_start_y=1,
            mcast_end_x=1,
            mcast_end_y=1,
        ),
        run.chip,
    )
    assert set(multicast.peers) == {(1, 1), (2, 1)}
    unknown = Transfer.parse(dict(row, type="READ_WITH_STATE", dx=0, dy=0), run.chip)
    assert not unknown.peers


def test_rate_is_payload_per_dispatch_window(trace):
    run = Run(trace)
    (entry,) = summarize(trace, run.events)
    assert entry["ticks"] == 20
    assert entry["networks"][0] == {"bytes": 32, "bytes_per_tick": 1.6}
    assert entry["sources"][0]["dram_channel"] == 0
    assert entry["sources"][1]["kind"] == "Tensix"
    assert run.clock is None
    assert rate_text(1.6) == "1.6 B/tick"
    assert rate_text(1.6, 500) == "1.6 B/tick · ~0.8 GB/s"
    file = next((trace / "traces/noc").glob("noc_trace*.json"))
    file.write_text(json.dumps(json.loads(file.read_text())[:-1]))
    (partial,) = summarize(trace, run.events)
    assert partial["networks"][1] == {"bytes": 32, "bytes_per_tick": None}


@pytest.mark.parametrize("filters", [{}, {"query": "matmul"}, {"step": 1}])
def test_profile_comparison_exports(trace, tmp_path, filters):
    from tt_explorer.comparison import compare_runs, export_comparison

    a, b = Run(trace), Run(trace)
    b.meta.update(precision="float32", optimizations={"optimization_level": 2})
    b.meta["noc_firmware"] = {"source": "brisc.cc", "sha256": "patched"}
    report = compare_runs(a, b, filters)
    assert any("precision" in warning for warning in report["warnings"])
    assert any("noc_firmware" in warning for warning in report["warnings"])
    assert any(row["setting"] == "optimization_level" for row in report["settings"])
    path = tmp_path / "compare.zip"
    export_comparison(report, path)
    with ZipFile(path) as archive:
        assert json.loads(archive.read("comparison.json")) == report
        for table in ("metrics", "groups"):
            csv_rows = list(csv.DictReader(StringIO(archive.read(table + ".csv").decode())))
            for raw, row in zip(csv_rows, report[table], strict=True):
                for k, v in row.items():
                    assert raw[k] == ("" if v is None else str(v))
    rows = {r["metric"]: r for r in report["metrics"]}
    indices = a.matching(**filters)
    assert rows["payload_bytes"]["baseline"] == a.stats.totals(indices)["payload_bytes"]
    if hasattr(a.stats, "chip_metrics"):
        peak = a.stats.map_maxima(indices).get(("links", "pressure_pct"))
        assert rows["pressure_pct"]["candidate"] == peak
        assert rows["pressure_pct"]["delta"] == (0 if peak is not None else None)
        assert rows["pressure_pct"]["candidate_covered"] == int(0 in indices)


@pytest.fixture
def viewer(trace, app):
    w = Viewer(trace.parents[1], trace, view="chip")
    w.resize(1450, 1000)
    w.show()
    app.processEvents()
    yield w
    w.close()


@pytest.fixture
def profile(trace):
    file = trace / "traces/metal/.logs/profile_log_device.csv"
    file.parent.mkdir(parents=True)
    file.write_text(
        "ARCH: blackhole, CHIP_FREQ[MHz]: 0\n"
        "PCIe slot, core_x, core_y, RISC processor type, timer_id, time[cycles since reset], "
        "data, run host ID, trace id, trace id counter, zone name, type\n"
        "0,1,1,BRISC,1,80,0,11,,,BRISC-FW,ZONE_START\n"
        "0,1,1,BRISC,2,100,0,11,,,BRISC-KERNEL,ZONE_START\n"
        "0,1,1,BRISC,2,115,0,11,,,BRISC-KERNEL,ZONE_END\n"
        "0,2,1,TRISC_0,3,105,0,11,,,TRISC-KERNEL,ZONE_START\n"
        "0,2,1,TRISC_0,3,120,0,11,,,TRISC-KERNEL,ZONE_END\n"
        "1,1,1,BRISC,2,12,0,11,,,BRISC-KERNEL,ZONE_START\n"
        "0,1,1,NCRISC,4,130,0,12,,,NCRISC-KERNEL,ZONE_START\n"
        "0,1,1,NCRISC,4,200,0,12,,,NCRISC-KERNEL,ZONE_END\n"
    )
    return file


def test_cycle_axis_and_scrubbing(profile, viewer, app):
    w = viewer
    t = w.history_panel.timeline
    assert w.history_panel.cycles_button.isChecked()
    assert w.history_panel.order_caption.isHidden()
    assert t.cycles == [KernelSpan(100, 120), KernelSpan(130, 200)]
    assert "Simulated cycles" in w.inspector.info.toPlainText()
    area = t.plot()
    assert t.interval(0, area)[1] == pytest.approx(area.width() * 0.2)
    point = QPointF(area.left() + area.width() * 0.4, area.center().y()).toPoint()
    QTest.mouseClick(t, Qt.MouseButton.LeftButton, pos=point)
    assert t.current == 1
    gap = QPointF(area.left() + area.width() * 0.25, area.center().y()).toPoint()
    QTest.mouseClick(t, Qt.MouseButton.LeftButton, pos=gap)
    assert t.current == 1
    # The step label covers the gap up to the next step's first kernel.
    QTest.mouseClick(t, Qt.MouseButton.LeftButton, pos=QPoint(gap.x(), 12))
    assert all(chart.current == 0 for chart, _ in w.history_panel.charts)
    QTest.mouseClick(t, Qt.MouseButton.LeftButton, pos=QPoint(point.x(), 12))
    assert t.current == 1
    w.history_panel.steps_button.click()
    assert not t.cycles and t.current == 1 and t.series == "noc"
    QTest.mouseClick(t, Qt.MouseButton.LeftButton, pos=point)
    assert t.current == 0
    w.step.setCurrentIndex(2)
    w.history_panel.cycles_button.click()
    app.processEvents()
    assert w.indices == [1] and w.step.currentData() == 1
    assert t.cycles == [KernelSpan(130, 200)] and t.current == 0
    assert t.interval(0, t.plot())[1] == pytest.approx(t.plot().width())


def test_step_guides_follow_filtered_operations(trace, app):
    file = trace / "reports/events.json"
    first, second = json.loads(file.read_text())
    extra = dict(first, id="extra", operation="Copy", dispatch_id=13)
    file.write_text(json.dumps([first, extra, second]))
    w = Viewer(trace.parents[1], trace)
    w.resize(1250, 920)
    w.show()
    app.processEvents()
    try:
        t = w.history_panel.timeline
        assert w.operations_panel.op_delegate.step_starts == {0, 2}
        assert all(chart.step_starts == [0, 2] for chart, _ in w.history_panel.charts)
        w.seek(2)
        QTest.mouseClick(t, Qt.MouseButton.LeftButton, pos=QPoint(int(t.plot().center().x()), 12))
        assert w.operations_panel.ops.currentRow() == 0
        w.search.setText("Copy")
        assert w.operations_panel.op_delegate.step_starts == {1, 2}
        assert t.step_starts == [0, 1]
        QTest.mouseClick(t, Qt.MouseButton.LeftButton, pos=QPoint(int(t.plot().right()) - 5, 12))
        assert w.operations_panel.ops.currentRow() == 1
    finally:
        w.close()


def test_default_metric_without_noc(trace, app):
    next((trace / "traces/noc").glob("*.json")).unlink()
    w = Viewer(trace.parents[1], trace)
    try:
        assert (
            w.history_panel.series.keys == ["compute"]
            and w.history_panel.timeline.series == "compute"
        )
        assert (
            w.history_panel.steps_button.isChecked()
            and not w.history_panel.cycles_button.isEnabled()
        )
    finally:
        w.close()


def test_incomplete_markers_and_axis_preference(trace, profile, app, tmp_path):
    settings = QSettings(str(tmp_path / "axis.ini"), QSettings.Format.IniFormat)
    profile.write_text(profile.read_text() + "0,2,1,BRISC,2,131,0,12,,,BRISC-KERNEL,ZONE_START\n")
    w = Viewer(trace.parents[1], trace, settings=settings)
    try:
        assert w.history_panel.timeline.cycles[1] == KernelSpan(130, None)
        assert w.history_panel.order_caption.text() == "1 INCOMPLETE"
        assert not w.history_panel.order_caption.isHidden()
        w.next.click()
        assert "Incomplete" in w.inspector.info.toPlainText()
        w.search.setText("Copy")
        assert (
            w.history_panel.steps_button.isChecked()
            and not w.history_panel.cycles_button.isEnabled()
        )
        assert w.history_panel.order_caption.isHidden()
        w.search.clear()
        assert w.history_panel.cycles_button.isChecked()
        w.history_panel.steps_button.click()
    finally:
        w.close()
    restored = Viewer(trace.parents[1], trace, settings=settings)
    try:
        assert (
            restored.history_panel.steps_button.isChecked()
            and restored.history_panel.cycles_button.isEnabled()
        )
        restored.history_panel.cycles_button.click()
        profile.unlink()
        restored.refresh(trace)
        assert (
            not restored.history_panel.cycles_button.isEnabled()
            and restored.history_panel.steps_button.isChecked()
        )
        assert restored.history_panel.prefer_cycles
    finally:
        restored.close()


def test_metric_checklist_and_shared_axis(profile, viewer, app):
    w = viewer
    menu = w.history_panel.series
    menu.showPopup()
    view = menu.view()

    def toggle(key):
        index = menu.model().index(menu.findData(key), 0)
        QTest.mouseClick(
            view.viewport(), Qt.MouseButton.LeftButton, pos=view.visualRect(index).center()
        )
        app.processEvents()
        assert view.isVisible()

    toggle("compute")
    toggle("logical")
    toggle("noc")
    assert menu.keys == ["transfer", "logical"]
    assert [t.series for t, _ in w.history_panel.charts] == menu.keys
    QTest.keyClick(view, Qt.Key.Key_Return)
    assert not view.isVisible() and menu.keys == ["transfer", "logical"]
    first, second = (t for t, _ in w.history_panel.charts)
    assert first.values == [64, None] and second.values == [4096, None]
    assert first.cycles == second.cycles and first.plot().width() == second.plot().width()
    QTest.mouseClick(second, Qt.MouseButton.LeftButton, pos=second.plot().center().toPoint())
    assert first.current == second.current == w.operations_panel.ops.currentRow() == 1
    w.history_panel.steps_button.click()
    assert not first.cycles and not second.cycles and first.current == second.current == 1
    w.phase.setCurrentIndex(1)
    assert first.values == [64] and second.values == [4096]
    w.history_panel.cycles_button.click()
    assert first.cycles == second.cycles == [KernelSpan(100, 120)]
    menu.showPopup()
    toggle("logical")
    toggle("transfer")  # Never remove the last metric.
    menu.hidePopup()
    assert menu.keys == ["transfer"] and len(w.history_panel.charts) == 1
    assert "Read" in w.history_panel.memory_value.text()


def test_timeline_divider_preserves_legend_and_selection(viewer, app):
    w = viewer
    label = w.history_panel.charts[0][1]
    legend = label.text()
    original = w.history_panel.sizes()[0]
    w.history_panel.moveSplitter(300, 1)
    app.processEvents()
    assert label.text() == "3.2 B/tick" and label.toolTip() == legend
    assert w.history_panel.timeline.current == 0 and w.history_panel.timeline.values == [3.2, None]
    w.history_panel.moveSplitter(original, 1)
    app.processEvents()
    assert label.text() == legend


def test_stacked_noc_chart(viewer, tmp_path):
    w = viewer
    assert w.history_panel.series.keys == ["noc", "compute", "transfer"]
    assert [chart.series for chart, _ in w.history_panel.charts] == w.history_panel.series.keys
    buttons = w.history_panel.findChildren(QToolButton, "help")
    assert len(buttons) == 4 and all(b.size() == QSize(21, 21) for b in buttons)
    assert w.history_panel.series.findData("noc0") == w.history_panel.series.findData("noc1") == -1
    assert w.history_panel.timeline.segments == [(1.6, 1.6), None]
    assert w.history_panel.timeline.values == [3.2, None]
    legend = w.history_panel.charts[0][1].text()
    assert "NoC 0" in legend and "NoC 1" in legend
    image = w.history_panel.timeline.grab().toImage()
    area = w.history_panel.timeline.plot()
    for n, fraction in enumerate((0.75, 0.25)):
        pos = QPointF(area.left() + area.width() / 8, area.top() + fraction * area.height())
        pixel = (pos * image.devicePixelRatio()).toPoint()
        assert image.pixelColor(pixel).name() == NETWORKS[n]
    w.active_chip.network.setCurrentIndex(1)
    assert w.history_panel.timeline.segments[0] == (1.6, 1.6)
    for query in ("", "copy"):
        w.search.setText(query)
        segments = w.history_panel.timeline.segments.copy()
        assert segments
        w.history_panel.series.select(["compute"])
        path = tmp_path / "rates.zip"
        export_run(w.run, path, w.indices)
        with ZipFile(path) as archive:
            rows = json.loads(archive.read("report.json"))["operations"]
            csv_rows = list(csv.DictReader(StringIO(archive.read("operations.csv").decode())))
            for segment, row, csv_row in zip(segments, rows, csv_rows, strict=True):
                for i, expected in enumerate(segment or (None, None)):
                    field = f"noc{i}_bytes_per_tick"
                    assert row[field] == expected
                    assert csv_row[field] == ("" if expected is None else str(expected))
        w.history_panel.series.select(["noc"])
    w.search.clear()
    w.history_panel.series.setCurrentIndex(w.history_panel.series.findData("logical"))
    assert not w.history_panel.timeline.segments and w.history_panel.timeline.values == [4096, None]


def test_activity_charts(viewer):
    w = viewer
    w.history_panel.series.setCurrentIndex(w.history_panel.series.findData("transfer"))
    assert w.history_panel.timeline.segments == [(32, 32), None]
    assert w.history_panel.timeline.values == [64, None]
    assert (
        "Read" in w.history_panel.memory_value.text()
        and "Write" in w.history_panel.memory_value.text()
    )
    w.history_panel.series.setCurrentIndex(w.history_panel.series.findData("utilization"))
    assert w.history_panel.timeline.values == [50, None] and w.history_panel.timeline.maximum == 100
    assert "1 / 2 Tensix cores" in w.history_panel.memory_value.text()
    w.next.click()
    assert w.history_panel.memory_value.text() == "Unavailable"
    w.history_panel.series.setCurrentIndex(w.history_panel.series.findData("compute"))
    # The fixture's matmul is missing its second operand; Copy has zero arithmetic work.
    assert w.history_panel.timeline.values == [None, 0]
    w.search.setText("Copy")
    assert w.history_panel.timeline.values == [0]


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


def test_export_from_cli(trace, profile, tmp_path, monkeypatch):
    monkeypatch.delenv("DISPLAY", raising=False)
    monkeypatch.setattr("tt_explorer.window.launch", lambda *_a, **_kw: pytest.fail("opened Qt"))
    (trace / "graphs/ops.mlir").write_text("%a = stablehlo.add %arg\n%b = ttnn.relu %a\n")
    (trace / "reports/lowering.json").write_text(
        json.dumps(
            [
                {"file": "graphs/ops.mlir", "line": n, "operation": op, "nodes": ["tt_forward:mm"]}
                for n, op in enumerate(("stablehlo.add", "ttnn.relu"), 1)
            ]
        )
    )
    destination = tmp_path / "reports/optimized.zip"
    assert (
        cli.main(
            [
                "--output",
                str(tmp_path),
                "--export",
                str(destination),
                "--phase",
                "forward",
                "--clock-mhz",
                "500",
                "--link-capacity",
                "8",
            ]
        )
        == 0
    )
    with ZipFile(destination) as archive:
        assert archive.testzip() is None
        report = json.loads(archive.read("report.json"))
        assert report["totals"]["event_ids"] == ["e0"]
        assert report["operations"][0]["estimated_gb_s"] == 1.6
        assert report["steps"][0]["cycles"] == 20
        assert report["phases"][0]["phase"] == "forward"
        assert report["tensors"][0]["logical_bytes"] == 4096
        assert [b["bytes"] for b in report["memory"]] == [200, 100]
        assert len(report["transfers"]) == 2
        assert report["transfers"][0]["source"] == [0, 0]
        assert report["transfers"][0]["destinations"] == [[1, 1]]
        assert report["links"] and report["noc"][0]["ticks"] == 20
        assert report["link_capacity_bpt"] == 8
        assert report["links"][0]["pressure_pct"] == 20
        flow = json.loads(archive.read("dataflow.json"))
        assert flow == report["dataflow"]
        assert flow["associations"][0]["node_id"] == "tt_forward:mm"
        assert flow["ir_dependencies"]["graphs/ops.mlir"][1]["parents"] == ["L1"]
        assert len(flow["events"]) == 1
        for name in (
            "operations",
            "steps",
            "layers",
            "tensors",
            "memory",
            "transfers",
            "links",
            "kernels",
        ):
            records = list(csv.DictReader(StringIO(archive.read(f"{name}.csv").decode())))
            assert len(records) == len(report[name])
        assert "1 of 2 calls selected" in archive.read("summary.md").decode()
    with pytest.raises(SystemExit):
        cli.main([str(trace), "--export", str(destination), "--module", "missing"])
    with pytest.raises(SystemExit):
        cli.main([str(trace), "--link-capacity", "nan"])
    with pytest.raises(ValueError, match="zip"):
        export_run(Run(trace), trace / "manifest.json")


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


def test_chip_camera_and_hit_testing(viewer, app):
    w = viewer
    pane = w.active_chip
    chip = pane.chip_map
    x, y, scale = chip.layout_grid()
    anchor = QPointF(x + 1.5 * scale, y + 1.5 * scale)
    wheel = QWheelEvent(
        anchor,
        chip.mapToGlobal(anchor),
        QPoint(),
        QPoint(0, 120),
        Qt.MouseButton.NoButton,
        Qt.KeyboardModifier.NoModifier,
        Qt.ScrollPhase.ScrollUpdate,
        False,
    )
    app.sendEvent(chip, wheel)
    nx, ny, ns = chip.layout_grid()
    assert ns > scale and pane.zoom_label.text() == "120%"
    assert (nx + 1.5 * ns, ny + 1.5 * ns) == pytest.approx((anchor.x(), anchor.y()))
    QTest.mouseClick(chip, Qt.MouseButton.LeftButton, pos=anchor.toPoint())
    assert chip.selected == (1, 1)
    QTest.mousePress(chip, Qt.MouseButton.MiddleButton, pos=anchor.toPoint())
    end = anchor.toPoint() + QPoint(12, 9)
    QTest.mouseMove(chip, end)
    QTest.mouseRelease(chip, Qt.MouseButton.MiddleButton, pos=end)
    assert chip.layout_grid()[0] == pytest.approx(nx + 12)
    assert chip.selected == (1, 1)
    pane.clear_core.click()
    chip.repaint()
    link, segments = next(iter(chip.geometry_by_link.items()))
    start, stop = segments[0]
    assert chip.link_at((start + stop) / 2) == link
    w.next.click()
    assert chip.zoom == pytest.approx(1.2)
    chip.zoom_at(100)
    assert chip.zoom == 8
    QTest.keyClick(chip, Qt.Key.Key_F)
    assert chip.layout_grid() == pytest.approx((x, y, scale))


@pytest.mark.parametrize("filtered", [False, True])
def test_model_paths_and_exports(trace, viewer, tmp_path, filtered):
    events = trace / "reports/events.json"
    links = trace / "reports/associations.json"
    graph = trace / "graphs/tt_forward.json"
    first, last = json.loads(events.read_text())
    node = json.loads(graph.read_text())["nodes"][0]
    modules = ["conv1", "relu", "conv1", "conv2"]
    nodes = {m: dict(node, id=f"tt_forward:{m}", name=m, module=m) for m in modules}
    graph.write_text(json.dumps({"nodes": list(nodes.values())}))
    calls = [dict(first, id=f"op{i}", dispatch_id=20 + i) for i in range(len(modules))]
    calls[0]["kernel_info"] = {
        "compute_kernels": [{"source": "compute.cpp"}],
        "datamovement_kernels": [{"source": "reader.cpp"}],
    }
    setup = dict(first, id="setup", attribution="compiler_generated")
    events.write_text(json.dumps([setup, *calls, last]))
    links.write_text(
        json.dumps(
            [
                {"event_id": call["id"], "node_id": nodes[m]["id"], "module": m}
                for call, m in zip(calls, modules)
            ]
        )
    )
    viewer.refresh(trace)
    viewer.tabs.arrange("columns")
    pane = viewer.tabs.visible("path")[0]
    assert pane.scope.currentData() == "model"
    if filtered:
        viewer.layer.setCurrentIndex(viewer.layer.findData("conv1"))
    pipeline = pane.pipeline
    pipeline.set_stage("Kernels", False)
    pipeline.set_stage("TT-XLA", False)
    path = tmp_path / "paths.zip"
    export_run(viewer.run, path, viewer.indices if filtered else None)
    with ZipFile(path) as archive:
        data = json.loads(archive.read("report.json"))["op_path"]
        records = list(csv.DictReader(StringIO(archive.read("op_path.csv").decode())))
    for record, row in zip(records, data, strict=True):
        assert json.loads(record.pop("event_ids")) == row["event_ids"]
        assert record == {k: str(v) for k, v in row.items() if k != "event_ids"}

    for mode in ("layered", "flame", "timeline"):
        pane.path_mode.setCurrentIndex(pane.path_mode.findData(mode))
        rows = pipeline.rows
        assert list(rows)[:3] == ["Model", "Pass", "PyTorch"]
        assert rows["Model"][0].stage.title == "cnn"
        assert rows["Model"][0].indices == pipeline.order
        assert [b.stage.title for b in rows["Pass"]] == (
            ["Step 0 · Forward"] if filtered else ["Step 0 · Forward", "Step 1 · Backward"]
        )
        titles = [b.stage.title for b in rows["PyTorch"]]
        if filtered:
            assert pipeline.order == [1, 3]
            assert [b.indices for b in rows["PyTorch"]] == [[1, 3]]
        elif mode == "timeline":
            assert pipeline.order == list(range(6))
            assert titles == ["Compiler Generated", *modules, "Unresolved"]
        else:
            assert pipeline.order == [1, 3, 2, 4, 0, 5]
            assert titles == ["conv1", "relu", "conv2", "Compiler Generated", "Unresolved"]
        plotted = [(name, b) for name, blocks in rows.items() for b in blocks]
        exported = [r for r in data if r["mode"] == mode]
        for (name, block), row in zip(plotted, exported, strict=True):
            assert (row["row"], row["stage"]) == (name, block.stage.name)
            assert (row["title"], row["detail"]) == (block.stage.title, block.stage.detail)
            assert row["event_ids"] == [viewer.run.events[i]["id"] for i in block.indices]
            assert row["calls"] == len(block.indices)
            if name == "Kernels":
                assert row["width"] == 0.5 and row["start"] in (0, 0.5)
            else:
                assert (row["start"], row["width"]) == (block.start, len(block.indices))
        pipeline.activate(rows["Pass"][0], 0)
        assert pipeline.highlight == set(rows["Pass"][0].indices)
        layer = next(b for b in rows["PyTorch"] if b.stage.title == "conv1")
        pipeline.activate(layer, 0)
        assert pipeline.highlight == {1, 3}


def test_layer_expansion_and_shared_selection(trace, viewer, app):
    event_file = trace / "reports/events.json"
    events = json.loads(event_file.read_text())
    events[0]["kernel_info"] = {
        "compute_kernels": [{"source": "mm.cpp"}],
        "datamovement_kernels": [{"source": "reader.cpp"}, {"source": "writer.cpp"}],
    }
    events.insert(
        0, dict(events[0], id="layout", dispatch_id=10, operation="Tilize", kernel_info={})
    )
    event_file.write_text(json.dumps(events))
    link_file = trace / "reports/associations.json"
    links = json.loads(link_file.read_text())
    link_file.write_text(json.dumps([dict(links[0], event_id="layout"), *links]))
    w = viewer
    w.refresh(trace)
    _, model = path_rows(w.run, range(3), 1, "model", "layered")
    assert [block.stage.title for block in model["PyTorch"]] == ["conv1", "Unresolved"]
    assert path_rows(w.run, range(3), 1, "operation", "layered")[0] == [1]
    w.tabs.arrange("grid")
    app.processEvents()
    assert w.tabs.views == ["path", "chip", "graph", "source"]
    path, chip, graph, source = (p.area.widget() for p in w.tabs.panes)
    pipeline = path.pipeline
    assert pipeline.scope == "model" and pipeline.order == [0, 1, 2]
    path.scope.setCurrentIndex(path.scope.findData("layer"))
    calls = pipeline.rows["TT-Metal"]
    assert [c.stage.title for c in calls] == ["Tilize", "Matmul"]
    assert [pipeline.rows[k][0].stage.title for k in ("Compute", "Data", "Data 2")] == [
        "mm",
        "reader",
        "writer",
    ]
    assert pipeline.current == 1
    card = next(
        item
        for item in pipeline.scene().items()
        if isinstance(item, PathCard) and item.block is calls[0]
    )
    pos = pipeline.mapFromScene(card.sceneBoundingRect().center())
    QTest.mouseClick(pipeline.viewport(), Qt.MouseButton.LeftButton, pos=pos)
    app.processEvents()
    assert w.operations_panel.ops.currentRow() == w.history_panel.timeline.current == 0
    assert chip.chip_map.group is None
    assert any(getattr(item, "active", False) for item in graph.graph.scene().items())
    pipeline.activate(pipeline.rows["Data"][0], 0)
    assert w.history_panel.timeline.current == 1 and chip.chip_map.group is not None
    assert "reader.cpp" in source.filename.text()
    path.scope.setCurrentIndex(path.scope.findData("model"))
    assert len(pipeline.rows["PyTorch"]) == 2
    path.path_mode.setCurrentIndex(path.path_mode.findData("flame"))
    assert len(pipeline.rows["Kernels"]) == 3
    path.path_mode.setCurrentIndex(path.path_mode.findData("timeline"))
    assert pipeline.order == [0, 1, 2]


def test_pane_switching_and_persistence(trace, app, tmp_path):
    settings = QSettings(str(tmp_path / "panes.ini"), QSettings.Format.IniFormat)
    w = Viewer(trace.parents[1], trace, settings=settings)
    w.resize(960, 960)
    w.show()
    app.processEvents()
    w.layout_picker.setCurrentIndex(w.layout_picker.findData("columns"))
    app.processEvents()
    assert w.tabs.views == ["path", "chip"]
    assert w.tabs.visible("path")[0].pipeline.isVisible() and w.active_chip.chip_map.isVisible()
    w.active_chip.chip_map.zoom_at(2)
    select = w.tabs.panes[0].selector
    select.setCurrentIndex(select.findData("chip"))
    assert w.tabs.views == ["chip", "chip"]
    left, right = w.tabs.visible("chip")
    assert left.chip_map.zoom == 1 and right.chip_map.zoom == 2
    left.map_controls.heat_mode.setCurrentIndex(left.map_controls.heat_mode.findData("dual"))
    assert left.chip_map.heat_mode == "dual" and right.chip_map.heat_mode == "combined"
    left.network.setCurrentIndex(1)
    right.network.setCurrentIndex(2)
    opts = left.map_controls
    opts.arrow.setCurrentIndex(opts.arrow.findData("byte_hops"))
    opts.heat.setCurrentIndex(opts.heat.findData("dram_bytes"))
    opts.show_arrows.setChecked(False)
    saved = opts.settings()
    assert left.chip_map.heat_max == 32 and right.chip_map.heat_key == "pressure_pct"
    assert not left.chip_map.show_arrows and right.chip_map.show_arrows
    assert [c.noc for c in left.commands] == [0]
    assert [c.noc for c in right.commands] == [1]
    w.tabs.rows[0].moveSplitter(380, 1)
    original = w.tabs.rows[0].sizes()
    w.tabs.arrange("rows")
    select.setCurrentIndex(select.findData("source"))
    assert w.tabs.views == ["source", "chip"]
    w.tabs.arrange("columns")
    app.processEvents()
    assert w.tabs.views == ["chip", "chip"]
    w.close()
    settings.sync()
    restored = Viewer(trace.parents[1], trace, settings=settings)
    restored.resize(960, 960)
    restored.show()
    app.processEvents()
    try:
        assert restored.tabs.views == ["chip", "chip"]
        left, right = restored.tabs.visible("chip")
        assert left.chip_map.zoom == 1 and right.chip_map.zoom == 2
        assert left.network.currentData() == 0 and right.network.currentData() == 1
        assert left.map_controls.settings() == saved
        assert left.chip_map.heat_mode == "combined"
        left.network.setCurrentIndex(0)
        assert left.chip_map.heat_mode == "dual" and right.chip_map.heat_mode == "combined"
        assert restored.tabs.rows[0].sizes() == original
        restored.tabs.arrange("rows")
        assert restored.tabs.views == ["source", "chip"]
        manifest = trace / "manifest.json"
        original = manifest.read_text()
        manifest.write_text(json.dumps(dict(json.loads(original), backend="cpu")))
        restored.refresh(trace)
        assert "chip" not in restored.tabs.views
        manifest.write_text(original)
        restored.refresh(trace)
        assert restored.tabs.views == ["source", "chip"]
        restored.search.setText("nothing matches")
        assert not restored.indices and not restored.tabs.visible("source")[0].code.toPlainText()
    finally:
        restored.close()


def test_restore_chip_without_direction_filter(trace, app, tmp_path):
    file = next((trace / "traces/noc").glob("noc_trace*.json"))
    rows = json.loads(file.read_text())
    # A write and the existing read return payload along the same physical route.
    rows.insert(1, dict(rows[1], noc="NOC_0", sx=0, sy=0, dx=1, dy=1, num_bytes=64))
    file.write_text(json.dumps(rows))
    settings = QSettings(str(tmp_path / "old.ini"), QSettings.Format.IniFormat)
    settings.setValue("workspace", {"layout": "single"})
    settings.setValue(
        "pane0", {"map": 0, "direction": 2, "link": [0, 0, 0, 1, 0], "chip_run": str(trace)}
    )
    w = Viewer(trace.parents[1], trace, view="chip", settings=settings)
    try:
        pane = w.active_chip
        assert pane.chip_map.selected_link == Link(0, (0, 0), (1, 0))
        assert pane.link_history[0] == 96
        assert len(pane.commands) == 2 and "Read/write" in pane.flow.text()
        pane.pick_core(None)
        assert len(pane.commands) == 3 and {t.read for t in pane.commands} == {True, False}
        assert "Transfer direction" not in {
            field.accessibleName() for field in pane.findChildren(QComboBox)
        }
    finally:
        w.close()
    assert "direction" not in settings.value("pane0")


def test_duplicate_panes_and_context_help(viewer, app):
    w = viewer
    w.tabs.arrange("columns")
    left = w.tabs.visible("path")[0]
    selector = w.tabs.panes[1].selector
    # Choosing the same view a second time must leave the original pane alone.
    left.path_mode.setCurrentIndex(left.path_mode.findData("flame"))
    left.pipeline.zoom(1.25)
    scale = left.pipeline.transform().m11()
    selector.setCurrentIndex(selector.findData("path"))
    right = w.tabs.visible("path")[1]
    right.path_mode.setCurrentIndex(right.path_mode.findData("timeline"))
    app.processEvents()
    assert left.pipeline.mode == "flame" and right.pipeline.mode == "timeline"
    assert left.pipeline.transform().m11() == scale
    w.next.click()
    assert left.pipeline.current == right.pipeline.current == 1
    assert left.pipeline.transform().m11() == scale

    def help_text(parent, name):
        button = next(
            b
            for b in parent.findChildren(QToolButton, "help")
            if b.isVisible() and b.accessibleName() == f"{name} help"
        )
        QTest.mouseClick(button, Qt.MouseButton.LeftButton)
        app.processEvents()
        popup = app.activePopupWidget()
        assert popup
        text = popup.findChild(QLabel).text()
        popup.close()
        return text

    def check_options(field):
        role = Qt.ItemDataRole.ToolTipRole
        tips = [field.itemData(i, role) for i in range(field.count())]
        assert len(set(tips)) == field.count()
        assert all(field.itemText(i) in tip and "<br>" in tip for i, tip in enumerate(tips))
        assert field.toolTip() == tips[field.currentIndex()]

    def hover_option(field, index):
        selected = field.currentIndex()
        field.showPopup()
        app.processEvents()
        view = field.view()
        viewport = view.viewport()
        pos = view.visualRect(view.model().index(index, 0)).center()
        event = QHelpEvent(QEvent.Type.ToolTip, pos, viewport.mapToGlobal(pos))
        app.sendEvent(viewport, event)
        text = QToolTip.text()
        QToolTip.hideText()
        field.hidePopup()
        assert field.currentIndex() == selected
        return text

    assert not left.findChildren(QToolButton, "help")
    check_options(left.path_mode)
    check_options(right.path_mode)
    check_options(left.scope)
    assert "Flame graph" in left.path_mode.toolTip()
    assert "Execution timeline" in right.path_mode.toolTip()
    assert "compiler stages" in hover_option(left.path_mode, 0)
    assert "same step and pass" in hover_option(left.scope, 1)
    assert left.stages_menu.toolTipsVisible()
    assert all(a.toolTip() != a.text() for a in left.stages_menu.actions())
    assert "multiple metrics" in help_text(w, "Timeline")
    assert "NoC 0" in help_text(w.history_panel.chart_scroll, "Timeline")
    w.history_panel.series.setCurrentIndex(w.history_panel.series.findData("logical"))
    assert "Padded size" in help_text(w, "Timeline")

    w.prev.click()
    w.tabs.choose(0, "chip")
    left = w.tabs.visible("chip")[0]
    left.pick_core((0, 0), source=True)
    left.chip_map.zoom_at(2)
    w.tabs.choose(1, "chip")
    right = w.tabs.visible("chip")[1]
    assert left.chip_map.selected == (0, 0) and left.chip_map.zoom == 2
    assert right.chip_map.selected is None and right.chip_map.zoom == 1
    right.map_mode.setCurrentIndex(right.map_mode.findData("shared"))
    controls = left.map_controls
    for field in (left.map_mode, left.network, controls.arrow, controls.heat, controls.heat_mode):
        check_options(field)
    assert [left.map_mode.itemText(i) for i in range(3)] == [
        "Physical routes",
        "Shared routes",
        "Direct connections",
    ]
    assert "Physical routes" in left.map_mode.toolTip()
    assert "multiple flows" in right.map_mode.toolTip()
    assert "skipping intermediate routers" in hover_option(left.map_mode, 2)
    assert "distinct route hops" in hover_option(controls.arrow, 1)
    assert "DRAM tile" in hover_option(controls.heat, 2)
    assert [b.accessibleName() for b in left.findChildren(QToolButton, "help")] == ["Chip help"]
    chip = help_text(left, "Chip")
    assert "Tensix" in chip and "DRAM" in chip and "click an arrow" in chip
    assert left.chip_map.selected == (0, 0)


def test_independent_source_and_graph_choices(trace, app, tmp_path):
    (trace / "graphs/fx.json").write_text('{"nodes":[]}')
    settings = QSettings(str(tmp_path / "views.ini"), QSettings.Format.IniFormat)
    w = Viewer(trace.parents[1], trace, view="path", settings=settings)
    w.show()
    w.tabs.arrange("columns")
    left = w.tabs.visible("path")[0]
    left.path_mode.setCurrentIndex(left.path_mode.findData("flame"))
    w.tabs.choose(1, "path")
    right = w.tabs.visible("path")[1]
    right.scope.setCurrentIndex(right.scope.findData("layer"))
    right.path_mode.setCurrentIndex(right.path_mode.findData("timeline"))
    w.tabs.choose(0, "graph")
    w.tabs.choose(1, "graph")
    left, right = w.tabs.visible("graph")
    right.files.setCurrentIndex(1)
    assert left.files.currentData() != right.files.currentData()
    w.tabs.choose(0, "source")
    w.tabs.choose(1, "source")
    left, right = w.tabs.visible("source")
    right.doc_choice.setCurrentIndex(1)
    assert left.filename.text() != right.filename.text()
    w.close()
    settings.sync()
    restored = Viewer(trace.parents[1], trace, settings=settings)
    restored.show()
    app.processEvents()
    try:
        a, b = restored.tabs.visible("source")
        assert a.filename.text() == left.filename.text()
        assert b.filename.text() == right.filename.text()
        for slot in (0, 1):
            restored.tabs.choose(slot, "graph")
        a, b = restored.tabs.visible("graph")
        assert a.files.currentIndex() == 0 and b.files.currentIndex() == 1
        for slot in (0, 1):
            restored.tabs.choose(slot, "path")
        a, b = restored.tabs.visible("path")
        assert a.pipeline.mode == "flame" and b.pipeline.mode == "timeline"
        assert a.pipeline.scope == "model" and b.pipeline.scope == "layer"
    finally:
        restored.close()


def test_runtime_mapping_and_fallback(trace):
    location = 'loc("same layer")'
    runtime = [
        {"step": 0, "phase": "forward", "location": location},
        {"step": 0, "phase": "forward", "location": location},
    ]
    (trace / "reports/runtime.json").write_text(json.dumps(runtime))
    log = trace / "logs/runtime.log"
    log.parent.mkdir()
    lines = [
        f'Executing operation: %1 = "ttnn.permute"() {location}\n',
        f'Executing operation: %2 = "ttnn.conv2d"() {location}\n',
    ]
    log.write_text("".join(lines))
    event = json.loads((trace / "reports/events.json").read_text())[0]
    records = [
        dict(event, **runtime[index], runtime_index=index, operation=name, id=f"e{i}")
        for i, (index, name) in enumerate(((0, "Permute"), (1, "Tilize"), (1, "Matmul")))
    ]
    (trace / "reports/events.json").write_text(json.dumps(records))
    link = json.loads((trace / "reports/associations.json").read_text())[0]
    (trace / "reports/associations.json").write_text(
        json.dumps([dict(link, event_id=e["id"]) for e in records])
    )
    run = Run(trace)
    for mode in ("layered", "flame", "timeline"):
        order, rows = path_rows(run, [0, 1, 2], 2, "layer", mode)
        assert order == [0, 1, 2]
        assert [(b.stage.title, b.indices) for b in rows["TT-NN"]] == [
            ("ttnn.permute", [0]),
            ("ttnn.conv2d", [1, 2]),
        ]
    log.write_text(lines[1])
    _, rows = path_rows(Run(trace), [0, 1, 2], 1, "layer", "layered")
    assert "TT-NN" not in rows
    assert [b.indices for b in rows["Runtime"]] == [[0], [1, 2]]


def test_torus_routes_and_wrap_picking():
    assert payload_route(4, 3, 0, (3, 2), ((1, 0),)) == (
        Link(0, (3, 2), (0, 2)),
        Link(0, (0, 2), (1, 2)),
        Link(0, (1, 2), (1, 0)),
    )
    reverse = payload_route(4, 3, 1, (0, 0), ((3, 1),))
    assert reverse == (Link(1, (0, 0), (0, 2)), Link(1, (0, 2), (0, 1)), Link(1, (0, 1), (3, 1)))
    assert [k.wraps for k in reverse] == [True, False, True]
    for link in reverse:
        geometry = {link: lane_segments(link, (30, 30, 35))}
        assert len(geometry[link]) == (2 if link.wraps else 1)
        for start, end in geometry[link]:
            assert hit_link(geometry, (start + end) / 2, 5) == link
    assert not payload_route(4, 3, 1, (0, 0), ((0, 0),))
    assert not payload_route(4, 3, 0, None, ((1, 2),))
    assert not payload_route(4, 3, 0, (1, 0), ((4, 1),))


def test_flow_branches_and_wrap_pulses(trace):
    chip = Run(trace).chip
    multicast = Transfer((2, 0), ((0, 1), (1, 1)), 0, "WRITE_", 32, 10, "BRISC", 0)
    routes = Routes(group_flows(chip, [multicast, multicast]))
    assert len(routes.flows) == 1 and routes.flows[0].size == 64
    assert routes.sources == {((2, 0), 0)}
    assert routes.receivers == {((0, 1), 0), ((1, 1), 0)}
    assert routes.last_hops == {Link(0, (0, 0), (0, 1)), Link(0, (1, 0), (1, 1))}
    wrap = Link(0, (2, 0), (0, 0))
    assert list(routes.moving(0)) == [(wrap, 0)]
    assert dict(routes.moving(0.5)) == {
        Link(0, (0, 0), (0, 1)): 0.5,
        Link(0, (0, 0), (1, 0)): 0.5,
    }
    grid = (0, 0, 40)
    segments = lane_segments(wrap, grid, continuous=True)
    assert pulse_position(segments, 0.25).x() > 100
    assert pulse_position(segments, 0.85).x() < 20
    turn = lane_segments(Link(0, (0, 0), (0, 1)), grid, continuous=True)
    assert segments[-1][-1] == turn[0][0]


def test_flow_hover_pin_and_reset(viewer, app):
    pane = viewer.active_chip
    chip = pane.chip_map
    chip.repaint()
    x, y, pitch = chip.layout_grid()
    QTest.mouseMove(chip, QPoint(round(x + pitch * 1.5), round(y + pitch * 1.5)))
    assert len(chip.preview.flows) == 2 and "2 flows" in pane.flow.text()
    hop = Link(0, (0, 0), (1, 0))
    a, b = chip.geometry_by_link[hop][0]
    pos = ((a + b) / 2).toPoint()
    QTest.mouseMove(chip, pos)
    assert chip.preview.links == {hop, Link(0, (1, 0), (1, 1))}
    assert "DRAM D0 (0, 0) → Tensix (1, 1)" in pane.flow.text()
    assert "32 B · 2 hops · NoC 0 · Read" in pane.flow.text()
    assert len(chip.transfers) == 2
    QTest.mouseClick(chip, Qt.MouseButton.LeftButton, pos=pos)
    assert chip.selected_link == hop and len(chip.transfers) == 1
    QTest.keyClick(chip, Qt.Key.Key_Escape)
    assert not chip.inspecting and len(chip.transfers) == 2
    pane.map_mode.setCurrentIndex(pane.map_mode.findData("endpoints"))
    app.processEvents()
    chip.repaint()
    edge = (1, 1), (0, 1), 1
    pos = chip.curves[edge].pointAtPercent(0.5).toPoint()
    QTest.mouseMove(chip, pos)
    assert chip.hover_pair == edge and "NoC 1 · Write" in pane.flow.text()
    QTest.mouseClick(chip, Qt.MouseButton.LeftButton, pos=pos)
    assert chip.selected_pair == edge and len(chip.transfers) == 1
    assert "PINNED PAIR" in viewer.core_info.toPlainText()
    pane.clear_core.click()
    assert not chip.inspecting and len(chip.transfers) == 2


def test_pin_aggregated_flow(trace, viewer, tmp_path):
    file = next((trace / "traces/noc").glob("noc_trace*.json"))
    rows = json.loads(file.read_text())
    rows[1:1] = [dict(rows[2], dx=2, dy=0, timestamp=t) for t in (12, 14)]
    file.write_text(json.dumps(rows))
    viewer.refresh(trace)
    pane = viewer.active_chip
    chip = pane.chip_map
    hop = Link(0, (1, 0), (1, 1))
    chip.set_hover(link=hop)
    assert chip.preview.sources == {((2, 0), 0)}
    assert "64 B · 3 hops" in pane.flow.text()
    pane.pick_link(hop)
    assert len(chip.transfers) == 2 and len(chip.overview.flows) == 1
    assert chip.map_data.links[hop]["bytes"] == 64 and chip.loads[hop]["bytes"] == 96
    pane.tx_next.click()
    assert "32 B · 3 hops" in pane.flow.text()
    path = tmp_path / "flows.zip"
    export_run(viewer.run, path)
    with ZipFile(path) as z:
        flows = json.loads(z.read("report.json"))["flows"]
        assert len(flows) == 3
        row = next(f for f in flows if f["source"] == [2, 0])
        assert row["commands"] == 2 and row["bytes"] == 64 and row["route_hops"] == 3
    pane.pick_core((0, 0))
    chip.set_hover(link=hop)
    pane.pick_link(hop)
    assert len(chip.choices) == 2 and chip.flow_index == 1
    assert chip.transfers[0].source == (0, 0)


def test_map_metrics_multicast_and_missing_data(trace):
    chip = Run(trace).chip
    broadcast = Transfer((0, 0), ((1, 1), (2, 1)), 0, "WRITE_", 32, 10, "BRISC", 0)
    short = Transfer((0, 0), ((1, 0),), 0, "WRITE_", 64, 12, "BRISC", 0)
    unknown = Transfer((1, 1), (), 0, "READ", 20, 15, "BRISC", 0)
    local = Transfer((2, 1), ((2, 1),), 1, "WRITE_", 16, 18, "BRISC", 0)
    commands = [broadcast, broadcast, short, unknown, local]
    assert distance(chip, broadcast) == (2.5, 4)
    assert distance(chip, unknown) == (None, None)
    assert distance(chip, local) == (0, 0)
    group = Traffic(transfers=commands, ticks=8)
    data = measure(chip, group, commands, capacity=10)
    hop = Link(0, (0, 0), (1, 0))
    row = data.links[hop]
    assert row["bytes"] == 128 and row["commands"] == 3
    assert row["bytes_per_tick"] == 16 and row["pressure_pct"] == 160
    assert row["flows"] == row["shared_flows"] == 2 and row["shared"]
    assert row["sources"] == 1 and row["destinations"] == 3
    assert row["distance_hops"] == (64 * 2.5 + 64) / 128
    assert row["byte_hops"] == 64 * 4 + 64
    assert data.links[Link(0, (1, 0), (1, 1))]["distance_hops"] == 2
    assert data.links[Link(0, (1, 0), (2, 0))]["shared_flows"] == 0
    pair = data.pairs[(0, 0), (2, 1), 0]
    assert pair["distance_hops"] == 3 and pair["byte_hops"] == 192
    assert pair["pressure_pct"] == 160 and pair["shared_flows"] == 2
    assert data.pairs[(2, 1), (2, 1), 1]["pressure_pct"] is None
    assert data.tiles[0, 0]["dram_bytes"] == 128
    assert data.tiles[1, 1]["received_bytes"] == 84 and data.tiles[1, 1]["active"] is None
    assert data.tiles[2, 1]["io_bytes"] == 96 and data.tiles[2, 1]["dram_bytes"] is None
    group.ticks = None
    partial = measure(chip, group, commands)
    assert partial.links[hop]["bytes_per_tick"] is None
    assert partial.links[hop]["pressure_pct"] is None
    assert partial.pairs[(0, 0), (2, 1), 0]["pressure_pct"] is None
    assert ("links", "pressure_pct") not in partial.maxima()


def test_network_comparison_measures_raw_differences(trace):
    chip = Run(trace).chip
    origin = (1, 1)
    commands = [
        Transfer(origin, ((2, 1),), 0, "WRITE_", 60, 10, "BRISC", 0),
        Transfer(origin, ((0, 1),), 0, "WRITE_", 40, 11, "BRISC", 0),
        Transfer(origin, ((0, 1),), 1, "WRITE_", 80, 12, "BRISC", 0),
    ]
    data = measure(chip, Traffic(ticks=10), commands, capacity=8)
    assert data.peak_pressure() == (125, 100)
    assert data.compare("links", "pressure_pct")[origin] == (125, 100, 25)
    assert data.compare("links", "flows")[origin] == (2, 1, 1)
    assert data.compare("links", "distance_hops")[origin] == pytest.approx((1.4, 1, 0.4))
    assert data.compare("pairs", "bytes")[origin] == (60, 80, -20)
    assert data.compare("links", "injected_bytes")[origin] == (100, 80, 20)
    assert data.compare("links", "transit_bytes")[2, 1] == (40, 0, 40)
    assert data.compare("links", "dram_bytes")[0, 1] == (40, 80, -40)
    assert data.compare("links", "dram_bytes")[origin] == (None, None, None)
    assert data.compare("links", "distance_hops")[2, 1] == (2, None, None)
    assert data.maxima()["noc_tiles", "injected_bytes"] == 100
    assert data.maxima()["tiles", "injected_bytes"] == 180
    partial = measure(chip, Traffic(), commands)
    assert partial.peak_pressure() == (None, None)
    for key in ("bytes_per_tick", "pressure_pct"):
        assert partial.compare("links", key)[origin] == (None, None, None)
    assert partial.compare("links", "bytes")[origin] == (100, 80, 20)


def test_comparison_colours_and_balance(trace):
    chip = Run(trace).chip
    samples = {
        (0, 0): (100, 0, 100),
        (1, 0): (0, 100, -100),
        (2, 0): (100, 100, 0),
        (0, 1): (0, 0, 0),
        (1, 1): (60, 20, 40),
        (2, 1): (20, 60, -40),
    }

    def colors(mode):
        image = compare_field(chip, samples, {}, 100, False, 0.45, 0, mode)
        return [
            image.pixelColor(int(PITCH * (x + BORDER + 0.5)), int(PITCH * (y + BORDER + 0.5)))
            for x, y in samples
        ]

    cyan, purple, white, cold, a, b = colors("dual")
    assert cyan.green() > cyan.red() and purple.red() > purple.green()
    assert white.red() == white.green() == white.blue() == 255 and cold.red() < 30
    assert a.green() > a.red() and b.red() > b.green()
    assert a.green() < cyan.green() and b.red() < purple.red()
    assert colors("imbalance")[:4] == [cyan, purple, cold, cold]
    assert compare_field(chip, samples, {}, None, False, 1, 1, "dual") is None


def test_comparison_controls_hover_and_filters(viewer, app):
    pane = viewer.active_chip
    chip, opts = pane.chip_map, pane.map_controls
    assert chip.heat_mode == "combined" and opts.peaks.isHidden()
    opts.heat.setCurrentIndex(opts.heat.findData("pressure_pct"))
    opts.heat_mode.setCurrentIndex(opts.heat_mode.findData("dual"))
    app.processEvents()
    peak = 100 * 1.6 / viewer.run.link_capacity
    assert chip.heat_max == 100 and opts.peaks.isVisible()
    assert opts.peaks.peaks == pytest.approx((peak, peak))
    assert chip.comparison[1, 1] == pytest.approx((0, peak, -peak))
    tip = chip.network_tooltip((1, 1), "router")
    assert "NoC 0" in tip and "NoC 1" in tip and "1.6 B/tick" in tip and "2.63 %" in tip
    dual = chip.field
    opts.heat_mode.setCurrentIndex(opts.heat_mode.findData("imbalance"))
    assert chip.field != dual and "−2.63 pp" in chip.network_tooltip((1, 1), "router")
    assert "±" in opts.legend.toolTip()
    assert chip.heat_max == 100
    pane.tx_next.click()
    assert opts.peaks.peaks == pytest.approx((peak, 0))
    opts.heat_mode.setCurrentIndex(opts.heat_mode.findData("dual"))
    assert pane.transfer.value() == 1
    pane.network.setCurrentIndex(2)
    assert chip.heat_mode == "combined" and opts.peaks.isHidden()
    pane.network.setCurrentIndex(0)
    assert chip.heat_mode == "dual" and opts.peaks.isVisible()
    assert opts.peaks.peaks == pytest.approx((peak, peak))
    opts.heat.setCurrentIndex(opts.heat.findData("off"))
    assert chip.heat_mode == "combined" and not opts.heat_mode.isEnabled()
    opts.heat.setCurrentIndex(opts.heat.findData("dram_bytes"))
    assert chip.heat_mode == "dual" and chip.comparison[0, 1] == (0, 32, -32)
    viewer.seek(1)
    assert chip.field is None and opts.peaks.isHidden()


def test_chip_metrics_export_full_and_filtered(trace, viewer, tmp_path):
    # Make the second dispatch the busiest, with incomplete timing.
    folder = trace / "traces/noc"
    rows = json.loads(next(folder.glob("noc_trace*.json")).read_text())
    rows.insert(1, dict(rows[2], dx=2, dy=0, timestamp=15))
    next(folder.glob("noc_trace*.json")).write_text(json.dumps(rows))
    second = dict(rows[1], run_host_id=12, num_bytes=256)
    (folder / "noc_trace_dev0_Copy_ID12.json").write_text(json.dumps([second]))
    (trace / "traces/allocations.csv").write_text(
        "pool,address,bytes,alloc_ns,free_ns,device,core_x,core_y\nDevice 0 L1,12,128,20,30,0,1,1\n"
    )
    viewer.refresh(trace)
    pane = viewer.active_chip
    chip, opts = pane.chip_map, pane.map_controls
    assert chip.arrow_key == "bytes" and chip.heat_key == "pressure_pct"
    assert chip.arrow_max == 256 and chip.heat_max == pytest.approx(
        100 * 3.2 / viewer.run.link_capacity
    )
    assert chip.map_data.tiles[1, 1]["l1_bytes"] == 128
    assert chip.map_data.tiles[2, 1]["l1_bytes"] is None
    assert chip.map_data.tiles[0, 0]["transit_bytes"] == 32

    def verify(name, filtered):
        path = tmp_path / f"{name}.zip"
        export_run(viewer.run, path, viewer.indices if filtered else None)
        with ZipFile(path) as z:
            report = json.loads(z.read("report.json"))
            operations = list(csv.DictReader(StringIO(z.read("operations.csv").decode())))
            assert report["totals"]["event_ids"] == (["e0"] if filtered else ["e0", "e1"])
            for table in ("links", "endpoint_pairs", "tiles", "transfers", "flows"):
                records = list(csv.DictReader(StringIO(z.read(f"{table}.csv").decode())))
                assert len(records) == len(report[table])
                for csv_row, row in zip(records, report[table], strict=True):
                    assert csv_row.keys() == row.keys()
                    for key, value in row.items():
                        if isinstance(value, (list, dict)):
                            assert json.loads(csv_row[key]) == value
                        else:
                            assert csv_row[key] == ("" if value is None else str(value))
        for pos in range(len(viewer.indices)):
            viewer.seek(pos)
            event = viewer.run.events[viewer.indices[pos]]["id"]
            opts.heat_mode.setCurrentIndex(opts.heat_mode.findData("dual"))
            assert opts.peaks.isVisible()
            if pos == 1:
                assert opts.peaks.peaks == (None, None)
                assert chip.heat_key == opts.heat.currentData() == "shared_flows"
                assert opts.settings()["heat"] == "pressure_pct"
                assert "timing" in opts.heat.toolTip()
            else:
                assert chip.heat_key == "pressure_pct"
            for noc, value in enumerate(opts.peaks.peaks):
                key = f"noc{noc}_peak_pressure_pct"
                assert report["operations"][pos][key] == value
                assert operations[pos][key] == ("" if value is None else str(value))

            def selected(table, event=event):
                return [r for r in report[table] if r["event_id"] == event]

            for f, row in zip(chip.overview.flows, selected("flows"), strict=True):
                assert row["source"] == list(f.source)
                assert row["destinations"] == list(map(list, f.targets))
                assert row["noc"] == f.noc and row["direction"] == f.direction
                assert row["commands"] == len(f.commands) and row["bytes"] == f.size
                assert row["route_hops"] == f.route_hops
            for t, row in zip(chip.transfers, selected("transfers"), strict=True):
                hops, tree = distance(chip.chip, t)
                assert (row["distance_hops"], row["route_hops"], row["byte_hops"]) == (
                    hops,
                    tree,
                    t.size * tree,
                )
            for mode, table, peak in (
                ("links", "links", "peak_link"),
                ("endpoints", "endpoint_pairs", "peak_pair"),
            ):
                pane.map_mode.setCurrentIndex(pane.map_mode.findData(mode))
                edges = {}
                for row in selected(table):
                    src, dst, noc = tuple(row["from"]), tuple(row["to"]), row["noc"]
                    edges[Link(noc, src, dst) if mode == "links" else (src, dst, noc)] = row
                data = chip.map_data
                domain = "links" if mode == "links" else "pairs"
                for key in ("uniform", *METRICS):
                    values = {edge: r[key] for edge, r in edges.items()}
                    assert {edge: r[key] for edge, r in getattr(data, domain).items()} == values
                    if key in ARROWS:
                        opts.arrow.setCurrentIndex(opts.arrow.findData(key))
                        assert chip.arrow_values == values
                    if key == "uniform":
                        continue
                    heat = data.outgoing(domain, key)
                    comparison = data.compare(domain, key)
                    if key in HEAT and (key != "pressure_pct" or data.timed):
                        opts.heat.setCurrentIndex(opts.heat.findData(key))
                        if mode == "links":
                            assert chip.link_heat == values
                        assert chip.tile_heat == heat and chip.comparison == comparison
                    for tile in selected("tiles"):
                        assert heat.get(tuple(tile["xy"])) == tile[peak][key]
                        assert (
                            list(comparison[tuple(tile["xy"])])
                            == tile[peak.replace("peak", "noc")][key]
                        )
                for key in TILE_METRICS:
                    heat = data.outgoing(domain, key)
                    assert heat == {tuple(t["xy"]): t[key] for t in selected("tiles")}
                    if key in NOC_TILE_METRICS:
                        comparison = data.compare(domain, key)
                        for tile in selected("tiles"):
                            assert list(comparison[tuple(tile["xy"])]) == tile["noc_tile"][key]
                        if key in HEAT:
                            opts.heat.setCurrentIndex(opts.heat.findData(key))
                            assert chip.tile_heat == heat and chip.comparison == comparison
            opts.heat.setCurrentIndex(opts.heat.findData("pressure_pct"))
        viewer.seek(0)
        assert chip.heat_key == "pressure_pct"
        pane.map_mode.setCurrentIndex(0)
        opts.arrow.setCurrentIndex(opts.arrow.findData("bytes"))
        opts.heat_mode.setCurrentIndex(0)

    verify("full", False)
    viewer.search.setText("Matmul")
    assert chip.arrow_max == 64
    verify("filtered", True)
    pane.tx_next.click()
    assert chip.arrow_max == 64  # Filtered dispatch scale stays stable.


def test_map_control_migration(app):
    legacy = {
        "arrow": "distance_hops",
        "heat": "active",
        "fixed": {"heat:active": 1},
        "scope": "fixed",
        "opacity": 0,
        "palette": "Viridis",
        "heat_mode": "dual",
    }
    controls = MapControls(combo, legacy)
    assert controls.settings() == {
        "arrow": "bytes",
        "heat": "pressure_pct",
        "heat_mode": "dual",
        "show_arrows": True,
    }
    assert tuple(controls.arrow.itemData(i) for i in range(controls.arrow.count())) == (
        "bytes",
        "byte_hops",
        "pressure_pct",
    )
    assert tuple(controls.heat.itemData(i) for i in range(controls.heat.count())) == (
        "pressure_pct",
        "shared_flows",
        "dram_bytes",
        "byte_hops",
        "off",
    )


def test_continuous_overlay_and_controls(viewer, app):
    pane = viewer.active_chip
    chip, opts = pane.chip_map, pane.map_controls
    assert opts.y() == pane.map_mode.parentWidget().y()
    assert chip.y() < 80
    link = Link(0, (0, 0), (1, 0))
    assert chip.arrow_fraction(link) == 1
    opts.show_arrows.setChecked(False)
    assert not chip.show_arrows and not opts.arrow.isEnabled()
    app.processEvents()
    field = chip.field
    assert field and len(opts.legend.entries) == 1
    x, y, s = chip.layout_grid()
    # The gap between two tiles is covered even with the arrows turned off.
    pos = QPoint(round(x + s), round(y + 0.62 * s))

    def pixel():
        image = chip.grab().toImage()
        return image.pixelColor(pos * image.devicePixelRatio())

    hot = pixel()
    chip.zoom_at(1.2)
    assert chip.field is field
    chip.fit()
    opts.heat.setCurrentIndex(opts.heat.findData("off"))
    assert chip.field is None and pixel() != hot
    opts.show_arrows.setChecked(True)
    assert len(opts.legend.entries) == 1
    viewer.tabs.arrange("columns")
    app.processEvents()
    split = viewer.active_chip
    assert split.chip_map.y() < 110
    assert split.map_controls.y() > split.map_mode.parentWidget().y()
    assert split.map_controls.options.isVisible()


def test_heat_wrap_stubs(trace):
    chip = Run(trace).chip
    wrap = Link(0, (2, 0), (0, 0))
    field = heat_field(chip, {}, {wrap: 32}, 32, False, 0.5, 1, "Monochrome")
    mid = field.width() // 2
    assert (
        field.pixelColor(3, 12).red() > 180 and field.pixelColor(field.width() - 4, 12).red() > 180
    )
    assert field.pixelColor(mid, 12).red() < 30


def click_inspector_link(view, text):
    cursor = view.document().find(text)
    assert not cursor.isNull()
    cursor.setPosition(cursor.selectionStart() + 1)
    view.setTextCursor(cursor)
    view.ensureCursorVisible()
    QTest.mouseClick(
        view.viewport(), Qt.MouseButton.LeftButton, pos=view.cursorRect(cursor).center()
    )


def test_shared_link_preview(viewer):
    pane = viewer.active_chip
    info = viewer.core_info
    assert "SHARED LINKS" not in info.toPlainText()
    # Each horizontal and vertical hop is used by at least two distinct flows.
    pane.chip_map.group.transfers = [
        Transfer((x, 0), ((dest, 1),), 0, "WRITE_", 32, 10, "BRISC", 0)
        for x in range(3)
        for dest in range(3)
        if x != dest
    ]
    # Rebuild the derived statistics after replacing the recorded commands.
    del viewer.run.stats
    pane.filter_traffic()
    text = info.toPlainText()
    assert text.index("TRANSFERS") < text.index("SHARED LINKS") < text.index("DATA SOURCES")
    assert text.count(" flows · ") == 3 and "Show more (3)" in text
    click_inspector_link(info, "Show more")
    assert info.toPlainText().count(" flows · ") == 6
    click_inspector_link(info, "Show less")
    assert info.toPlainText().count(" flows · ") == 3
    click_inspector_link(info, "Show more")
    pane.network.setCurrentIndex(1)
    assert "Show more" in info.toPlainText()


def test_memory_address_toggle(viewer, app):
    inspector = viewer.inspector
    memory = inspector.memory
    inspector.setCurrentWidget(memory)
    app.processEvents()
    text = memory.toPlainText()
    assert "Live at dispatch" in text and "TENSOR FOOTPRINT" in text
    assert "0x00000001" not in text
    click_inspector_link(memory, "Show live addresses")
    assert "0x00000001" in memory.toPlainText()
    click_inspector_link(memory, "Hide live addresses")
    assert "0x00000001" not in memory.toPlainText()
    click_inspector_link(memory, "Show live addresses")
    viewer.next.click()
    assert "Show live addresses" in memory.toPlainText()
    click_inspector_link(memory, "Show live addresses")
    assert "0x00000001" not in memory.toPlainText() and "0x00000002" in memory.toPlainText()


def test_details_and_run_context(viewer, trace):
    events = trace / "reports/events.json"
    first, second = json.loads(events.read_text())
    first["program_hash"] = "abc123"
    events.write_text(json.dumps([first, second]))
    viewer.select_run(trace)
    details = viewer.inspector.info.toPlainText()
    assert "Device" not in details.splitlines()
    assert "abc123" not in details and "GRAPH ORIGIN" not in details
    assert "Program cache" in details and "TENSORS" in details
    raw = json.loads(viewer.inspector.raw.toPlainText())
    assert raw["event"]["program_hash"] == "abc123" and raw["event"]["attribution"] == "source"
    assert raw["links"][0]["node_id"] == "tt_forward:mm"
    assert raw["run"] == {"experiment": "cnn", "backward": "native"}
    second["device"] = 1
    events.write_text(json.dumps([first, second]))
    viewer.select_run(trace, step=0)
    assert "Device" in viewer.inspector.info.toPlainText().splitlines()


def test_pin_shared_link(trace, app):
    file = next((trace / "traces/noc").glob("noc_trace*.json"))
    rows = json.loads(file.read_text())
    rows.insert(1, dict(rows[2], dy=1, dx=0, timestamp=15))
    # Both reads finish on the southbound hop at x=1 after the X turn.
    rows[1].update(dx=2, dy=0)
    file.write_text(json.dumps(rows))
    w = Viewer(trace.parents[1], trace)
    w.resize(1200, 850)
    w.show()
    app.processEvents()
    try:
        pane = w.active_chip
        m = pane.chip_map
        assert "Click an arrow" not in w.core_info.toPlainText()
        assert "Modeled routes:" not in w.core_info.toPlainText()
        shared = Link(0, (1, 0), (1, 1))
        assert m.loads[shared]["shared"] and m.loads[shared]["commands"] == 2
        pane.map_mode.setCurrentIndex(pane.map_mode.findData("shared"))
        m.repaint()
        assert all(m.loads[hop]["shared"] for hop in m.geometry_by_link)
        a, b = m.geometry_by_link[shared][0]
        QTest.mouseClick(m, Qt.MouseButton.LeftButton, pos=((a + b) / 2).toPoint())
        assert m.selected_link == shared
        assert len(pane.commands) == 1 and w.history_panel.timeline.values == [3.2, None]
        assert w.history_panel.series.currentData() == "noc-link"
        assert w.history_panel.series.keys == ["noc-link", "noc", "compute", "transfer"]
        assert "FLOWS" in w.core_info.toPlainText()
        assert len(m.choices) == 2 and m.flow_index == 0
        click_inspector_link(w.core_info, "External (2, 0) → Tensix")
        assert m.flow_index == 1 and m.transfers[0].source == (2, 0)
        assert w.history_panel.timeline.values == [3.2, None]
        click_inspector_link(w.core_info, "Show all flows")
        assert len(m.transfers) == 2 and m.flow_index is None
        pane.tx_next.click()
        assert len(m.transfers) == 1 and m.loads[shared]["bytes"] == 64
        controls = pane.map_controls
        controls.arrow.setCurrentIndex(controls.arrow.findData("byte_hops"))
        controls.heat.setCurrentIndex(controls.heat.findData("pressure_pct"))
        controls.show_arrows.setChecked(False)
        assert pane.transfer.value() == 1 and m.selected_link == shared
        assert m.arrow_values[shared] == 64
        assert m.link_heat[shared] == pytest.approx(100 * 1.6 / w.run.link_capacity)
        assert w.history_panel.timeline.values == [3.2, None]
        w.next.click()
        assert m.selected_link == shared and not pane.commands
        assert m.field is None and m.heat_max is None
        w.prev.click()
        assert len(pane.commands) == 1 and len(m.choices) == 2
        pane.clear_core.click()
        assert m.selected_link is None and len(pane.commands) == 3
        assert w.history_panel.series.currentData() == "noc"
        assert w.history_panel.series.keys == ["noc", "compute", "transfer"]
    finally:
        w.close()


def test_viewer_navigation_and_chip(trace, app):
    w = Viewer(trace.parents[1], trace)
    w.show()
    app.processEvents()
    try:
        pane = w.active_chip
        assert w.tabs.currentWidget() == pane
        info = w.core_info.toPlainText()
        assert "PHYSICAL XY" not in info and "Tensix tiles" not in info
        assert "TRANSFERS" in info and "DATA SOURCES" in info and "PAYLOAD DIRECTION" in info
        assert "B/tick" not in info.split("DATA SOURCES")[0] and "32 B" in info
        assert "B/tick" in pane.flow.text()
        assert pane.chip_title.text().split() == ["Matmul", "·", "#11"]
        assert w.operations_panel.total.isHidden() and w.status.isHidden()
        assert len(pane.commands) == 2
        assert w.history_panel.timeline.values == [3.2, None]
        pane.pick_core((0, 0), source=True)
        assert len(pane.commands) == 1 and pane.commands[0].source == (0, 0)
        pane.pick_core((0, 1), source=True)
        assert len(pane.commands) == 0
        pane.clear_core.click()
        pane.tx_next.click()
        assert len(pane.chip_map.transfers) == 1 and pane.chip_map.transfers[0].read
        pane.tx_all.click()
        pane.network.setCurrentIndex(2)
        assert len(pane.commands) == 1 and not pane.commands[0].read
        x, y, s = pane.chip_map.layout_grid()
        QTest.mouseClick(
            pane.chip_map, Qt.MouseButton.LeftButton, pos=QPoint(int(x + s / 2), int(y + 1.5 * s))
        )
        info = w.core_info.toPlainText()
        assert "DRAM channel 0" in info and "Channel capacity" in info
        assert "PHYSICAL XY" not in info
        pane.clear_core.click()
        w.next.click()
        assert w.history_panel.timeline.current == 1 and not pane.commands
        w.tabs.setCurrentIndex(0)
        w.search.setText("Matmul")
        assert w.indices == [0]
        assert (
            w.operations_panel.total.text() == "1 / 2" and not w.operations_panel.total.isHidden()
        )
        w.show_docs(w.run.stages(0)[0].documents)
        assert "self.conv1" in w.tabs.visible("source")[0].code.toPlainText()
        w.search.setText("missing")
        assert not w.indices and not w.prev.isEnabled() and not w.next.isEnabled()
        w.search.clear()
        assert w.operations_panel.total.isHidden()
        assert not w.prev.isEnabled() and w.next.isEnabled()
        QTest.keyClick(w, Qt.Key.Key_Right)
        assert w.operations_panel.ops.currentRow() == 1 and not w.next.isEnabled()
        QTest.keyClick(w, Qt.Key.Key_Left)
        assert w.operations_panel.ops.currentRow() == 0
        w.tabs.setCurrentIndex(1)
        assert w.tabs.visible("graph")[0].graph.scene().items()
        area = w.history_panel.timeline.plot()
        QTest.mouseClick(
            w.history_panel.timeline, Qt.MouseButton.LeftButton, pos=area.topLeft().toPoint()
        )
        assert w.operations_panel.ops.currentRow() == 0
    finally:
        w.close()


def test_empty_store_and_cli(tmp_path, app, trace, monkeypatch):
    w = Viewer(tmp_path / "empty")
    assert not w.indices and "No runs" in w.status.text()
    assert not w.status.isHidden()
    assert not w.check_button.isEnabled()
    w.select_run(tmp_path / "missing")
    assert "Cannot load run" in w.status.text() and not w.status.isHidden()
    w.select_run(trace)
    assert w.status.isHidden()
    assert w.check_button.isEnabled()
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


def test_file_menu_switches_and_reloads_saved_runs(viewer, trace, app, monkeypatch):
    w = viewer
    menu = w.file_menu.menu()
    menu.aboutToShow.emit()
    actions = {a.text().split("\t")[0]: a for a in menu.actions()}
    modes = []
    monkeypatch.setattr(w.profile, "configure", modes.append)
    for title in ("New profile…", "Duplicate and edit…", "Run again"):
        actions[title].trigger()
    assert modes == ["new", "duplicate", "again"]
    assert w.project.text() == "cnn / trial"
    assert w.badge.x() == w.project.x() + w.project.full_width + w.run_controls.layout().spacing()

    other = copytree(trace, trace.with_name("second"))
    manifest = other / "manifest.json"
    name = "Long project name " * 12
    meta = json.loads(manifest.read_text())
    meta.update(profile={"name": name}, precision="bfloat16")
    manifest.write_text(json.dumps(meta))
    actions["Reload runs"].trigger()
    assert w.run.path == trace
    saved = actions["Saved runs"].menu()
    saved.aboutToShow.emit()
    assert [a.isChecked() for a in saved.actions()] == [True, False]
    saved.actions()[1].trigger()
    app.processEvents()
    assert w.run.path == other
    assert w.project.toolTip() == f"{name} / second"
    assert w.project.text().endswith("…")
    assert w.badge.text() == "TT-Sim   ·   BF16"
    menu.aboutToShow.emit()
    saved.aboutToShow.emit()
    assert [a.isChecked() for a in saved.actions()] == [False, True]


def test_header_wraps_without_resetting_filters(viewer, app):
    w = viewer
    w.step.setCurrentIndex(1)
    w.phase.setCurrentIndex(1)
    w.layer.setCurrentIndex(1)
    w.search.setText("Matmul")
    fields = [w.step, w.phase, w.layer, w.search]
    for width in (1920, 960, 520, 960, 1510):
        w.resize(width, 900)
        app.processEvents()
        assert w.check_button.isVisible() == w.badge.isVisible() == (width >= 760)
        if w.badge.isVisible():
            assert w.check_button.parentWidget() is w.run_controls
            gap = w.check_button.x() - w.badge.x() - w.badge.width()
            assert gap == w.run_controls.layout().spacing()
            assert w.check_button.y() == w.badge.y()
        positions = [control.mapTo(w, QPoint()) for control in (w.prev, w.next, *fields)]
        first = w.file_menu.mapTo(w, QPoint()).y()
        assert len({p.y() for p in positions[2:]}) == 1
        assert positions[0].y() == positions[1].y()
        if width >= 1510:
            assert all(p.y() == first for p in positions)
        else:
            assert positions[-1].y() > first
        assert len({first, *(p.y() for p in positions)}) <= 2
        assert all(a.x() + a.width() <= b.x() for a, b in pairwise(fields))
        assert positions[-1].x() + w.search.width() <= width
        assert w.indices == [0] and w.search.text() == "Matmul"
        assert all(f.currentIndex() == 1 for f in fields[:3])


def test_half_screen_and_panel_shortcuts(trace, app):
    w = Viewer(trace.parents[1], trace)
    w.resize(960, 1000)
    w.show()
    app.processEvents()
    try:
        assert w.width() == 960
        assert w.windowHandle().minimumWidth() <= 960
        assert all(w.body.sizes()) and w.history_panel.timeline.isVisible()
        assert w.filters.y() == w.navigation.y()
        initial = w.body.sizes()
        for key, panel in (
            (Qt.Key.Key_1, w.operations_panel),
            (Qt.Key.Key_2, w.inspector),
            (Qt.Key.Key_3, w.history_panel),
        ):
            QTest.keyClick(w, key, Qt.KeyboardModifier.ControlModifier)
            assert panel.isHidden()
        assert w.tabs.width() > initial[1]
        w.resize(1400, 900)
        app.processEvents()
        assert all(w.body.sizes()) and w.history_panel.timeline.isVisible()
        w.resize(960, 1000)
        app.processEvents()
        assert not w.operations_panel.ops.isVisible() and not w.inspector.isVisible()
        assert not w.history_panel.timeline.isVisible()
    finally:
        w.close()


def test_wide_header_keeps_title_next_to_logo(trace, app):
    w = Viewer(trace.parents[1], trace)
    w.resize(3200, 900)
    w.show()
    app.processEvents()
    try:
        assert w.brand.isVisible()
        gap = w.brand.x() - w.logo.x() - w.logo.pixmap().deviceIndependentSize().width()
        assert gap == w.run_controls.layout().spacing()
    finally:
        w.close()


def test_narrow_viewer(trace, app):
    w = Viewer(trace.parents[1], trace)
    w.resize(780, 850)
    w.show()
    app.processEvents()
    try:
        assert w.filters.y() > w.run_controls.y()
        assert w.operations_panel.ops.isVisible() and not w.inspector.isVisible()
        w.panel_buttons["inspector"].click()
        assert (
            not w.operations_panel.ops.isVisible()
            and w.inspector.isVisible()
            and w.tabs.isVisible()
        )
        w.resize(520, 560)
        app.processEvents()
        assert w.size() == QSize(520, 560)
        assert w.tabs.isVisible() and not w.history_panel.timeline.isVisible()
        assert w.active_chip.chip_map.geometry().bottom() < w.active_chip.flow.y()
        w.panel_buttons["operations"].click()
        assert w.operations_panel.ops.isVisible() and w.tabs.isHidden()
        QTest.keyClick(w, Qt.Key.Key_Escape)
        assert w.tabs.isVisible() and not w.operations_panel.ops.isVisible()
    finally:
        w.close()


def test_layout_restored(trace, app, tmp_path):
    settings = QSettings(str(tmp_path / "viewer.ini"), QSettings.Format.IniFormat)
    w = Viewer(trace.parents[1], trace, settings=settings)
    w.resize(760, 750)
    w.show()
    app.processEvents()
    w.body.moveSplitter(230, 1)
    w.vertical.moveSplitter(400, 1)
    initial = w.history_panel.timeline_summary.width()
    w.history_panel.moveSplitter(435, 1)
    app.processEvents()
    assert w.history_panel.timeline_summary.width() > initial
    assert (
        w.history_panel.cycles_button.mapTo(w.history_panel, QPoint()).x()
        + w.history_panel.cycles_button.width()
        < 435
    )
    sizes = w.body.sizes(), w.vertical.sizes(), w.history_panel.sizes()
    # Qt clamps restored geometry to the available screen on high-DPI desktops.
    w.resize(w.minimumSize())
    w.close()
    restored = Viewer(trace.parents[1], trace, settings=settings)
    restored.show()
    app.processEvents()
    try:
        assert restored.size() == w.minimumSize()
        restored.resize(760, 750)
        app.processEvents()
        assert (
            restored.body.sizes(),
            restored.vertical.sizes(),
            restored.history_panel.sizes(),
        ) == sizes
    finally:
        restored.close()


def test_viewer_snapshot(app, trace, tmp_path):
    image = tmp_path / "chip.png"
    assert cli.main([str(trace), "--view", "chip", "--screenshot", str(image)]) == 0
    assert QImage(str(image)).size() == QSize(1460, 954) * app.primaryScreen().devicePixelRatio()
