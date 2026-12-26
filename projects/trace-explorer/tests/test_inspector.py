import json

import pytest
from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest

from tt_explorer.window import Viewer
from tt_topology import Link
from tt_trace.noc import Transfer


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
        assert w.tabs.visible("chip") == [pane]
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
        w.tabs.open_view("path")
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
        w.tabs.open_view("graph")
        assert w.tabs.visible("graph")[0].graph.scene().items()
        area = w.history_panel.timeline.plot()
        QTest.mouseClick(
            w.history_panel.timeline, Qt.MouseButton.LeftButton, pos=area.topLeft().toPoint()
        )
        assert w.operations_panel.ops.currentRow() == 0
    finally:
        w.close()
