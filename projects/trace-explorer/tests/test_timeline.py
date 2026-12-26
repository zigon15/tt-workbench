import csv
import json
from io import StringIO
from zipfile import ZipFile

import pytest
from PySide6.QtCore import QPoint, QPointF, QSettings, QSize, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QToolButton

from tt_explorer.exports.performance import export_run
from tt_explorer.ui.style import NETWORKS
from tt_explorer.window import Viewer
from tt_trace.cycles import KernelSpan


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
