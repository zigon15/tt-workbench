"""Chip inspection uses payload endpoints; the time slider uses command issue ticks."""

import json
from dataclasses import replace

import pytest
from PySide6.QtCore import QPoint
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QToolTip

from tt_explorer.chip.flows import Routes
from tt_explorer.chip.navigation import MAX_POSITION, IssueWindows
from tt_topology import Link, payload_route
from tt_trace.noc import Transfer
from tt_trace.traffic import group_flows


def write(src, targets, noc=0, tick=5):
    return Transfer(src, tuple(targets), noc, "WRITE_", 32, tick, "BRISC", 0)


@pytest.mark.parametrize("noc", [0, 1])
def test_multicast_hover_is_branch_specific(viewer, noc):
    chip = viewer.run.chip
    src, left, right = (0, 0), (1, 1), (2, 1)
    command = write(src, [left, right], noc)
    overview = Routes(group_flows(chip, [command, command]))
    incoming = overview.connections(left, "incoming", 0)
    assert incoming == {(src, left, noc): 1}
    branch = overview.project(chip, incoming, 1)
    assert branch.receivers == {(left, noc)}
    assert branch.links == set(payload_route(chip.width, chip.height, noc, src, (left,)))
    assert branch.flows[0].size == 64
    assert overview.flows[0].targets == (left, right)
    assert overview.connections(left, "outgoing", 0) == {}
    assert overview.connections(left, "both", 0) == incoming
    outgoing = overview.connections(src, "outgoing", 1)
    assert overview.project(chip, outgoing, 1).links == overview.links
    assert set(outgoing) == {(src, left, noc), (src, right, noc)}
    assert all(level == 1 for level in outgoing.values())
    trunk = Link(0, src, (1, 0)) if noc == 0 else Link(1, src, (0, 1))
    leaf = Link(0, (1, 0), left) if noc == 0 else Link(1, right, left)
    assert overview.preview_edge(chip, trunk, None).links == overview.links
    assert overview.preview_edge(chip, leaf, None).links == branch.links
    assert overview.preview_edge(chip, None, (src, left, noc)).pairs == branch.pairs


def test_depth_uses_endpoints_and_stops_at_cycles(viewer):
    chip = viewer.run.chip
    a, b, c, d = (0, 0), (2, 1), (1, 1), (0, 1)
    router = (1, 0)
    commands = [
        write(a, [b]),
        write(a, [b], 1),
        write(b, [c], 1),
        write(c, [d]),
        write(d, [a]),
        write(router, [d]),
        write(d, [d]),
    ]
    routes = Routes(group_flows(chip, commands))
    one = routes.connections(a, "outgoing", 1)
    assert one == {(a, b, 0): 1, (a, b, 1): 1}
    assert Link(0, a, router) in routes.project(chip, one, 1).links
    assert routes.connections(a, "outgoing", 2) == {**one, (b, c, 1): 2}
    all_levels = routes.connections(a, "outgoing", 0)
    assert all_levels == {**one, (b, c, 1): 2, (c, d, 0): 3}
    expanded = routes.project(chip, all_levels, 3)
    assert expanded.opacity((a, b, 0)) > expanded.opacity((b, c, 1)) > expanded.opacity((c, d, 0))
    # A deeper route can reuse a direct link. Keep its strongest emphasis.
    assert expanded.opacity(Link(0, (1, 0), (2, 0))) == 1
    assert routes.connections(c, "incoming", 2) == {(b, c, 1): 1, (a, b, 0): 2, (a, b, 1): 2}


def test_progressive_hover_follows_reads_and_resets(viewer):
    pane = viewer.active_chip
    chip, controls = pane.chip_map, pane.map_controls
    source, core, sink = (0, 0), (1, 1), (0, 1)
    controls.direction.setCurrentIndex(controls.direction.findData("outgoing"))
    chip.set_hover(tile=source)
    assert chip.preview.pairs == {(source, core, 0)}
    assert not chip.expand_timer.isActive() and not controls.delay.isEnabled()
    controls.depth.setCurrentIndex(controls.depth.findData(0))
    assert controls.delay.isEnabled() and chip.expand_timer.interval() == 2000
    assert chip.expand_timer.isActive()
    controls.delay.setValue(0.5)
    assert chip.expand_timer.interval() == 500
    chip.expand_timer.timeout.emit()
    assert chip.hover_depth == 2 and not chip.expand_timer.isActive()
    assert chip.preview.pairs == {(source, core, 0), (core, sink, 1)}
    assert "Depth 2" in pane.flow.text()
    chip.repaint()
    chip.set_hover(tile=core)
    assert chip.hover_depth == 1 and chip.preview.pairs == {(core, sink, 1)}
    controls.direction.setCurrentIndex(controls.direction.findData("incoming"))
    chip.set_hover(tile=sink)
    assert chip.expand_timer.isActive() and chip.preview.pairs == {(core, sink, 1)}
    controls.progressive.setChecked(False)
    assert chip.hover_depth == 2 and not chip.expand_timer.isActive()
    assert not controls.delay.isEnabled()
    controls.progressive.setChecked(True)
    assert chip.expand_timer.isActive()
    pane.network.setCurrentIndex(pane.network.findData(1))
    assert not chip.expand_timer.isActive() and chip.hover is None
    chip.set_hover(tile=sink)
    assert chip.reachable_depth == 1
    chip.set_hover()
    assert not chip.preview and chip.hover_depth == 0


def test_map_tooltips_do_not_gate_hover_or_pulses(viewer, app, monkeypatch):
    pane = viewer.active_chip
    chip = pane.chip_map
    shown = []
    monkeypatch.setattr(QToolTip, "showText", lambda pos, text, *_: shown.append(text))
    for enabled in (False, True):
        pane.map_controls.tooltips.setChecked(enabled)
        pane.map_mode.setCurrentIndex(0)
        app.processEvents()
        chip.repaint()
        x, y, s = chip.layout_grid()
        QTest.mouseMove(chip, QPoint(round(x + 1.5 * s), round(y + 1.5 * s)))
        assert chip.preview.pulses
        a, b = chip.geometry_by_link[Link(0, (0, 0), (1, 0))][0]
        QTest.mouseMove(chip, ((a + b) / 2).toPoint())
        assert chip.hover_link and chip.preview.pulses
        pane.map_mode.setCurrentIndex(pane.map_mode.findData("endpoints"))
        app.processEvents()
        chip.repaint()
        pair = ((1, 1), (0, 1), 1)
        QTest.mouseMove(chip, chip.curves[pair].pointAtPercent(0.5).toPoint())
        assert chip.hover_pair == pair and chip.preview.pulses
        assert len(shown) == (3 if enabled else 0)


def test_issue_windows_preserve_equal_ticks_idle_gaps_and_large_offsets():
    start = 2**52
    commands = [write((0, 0), [(1, 0)], tick=start + t) for t in (0, 0, 3, 4, 13)]
    windows = IssueWindows(commands, 4)
    assert windows.count == 4 and windows.select(0) == commands
    assert windows.select(1) == commands[:3] and windows.select(2) == commands[3:4]
    assert windows.select(3) == [] and windows.select(4) == commands[4:]
    assert windows.bounds(4) == (start + 12, start + 14)
    wide = IssueWindows([commands[0], replace(commands[0], timestamp=start + 2**40)], 1)
    assert wide.count <= MAX_POSITION and wide.select(wide.count) == wide.commands[-1:]
    assert IssueWindows([], 0).count == 0


def test_flow_navigation_grouping_pinning_and_filtering(trace, viewer):
    file = next((trace / "traces/noc").glob("noc_trace*.json"))
    rows = json.loads(file.read_text())
    rows[1:1] = [dict(rows[2], timestamp=19), dict(rows[2], timestamp=17, noc="NOC_1")]
    file.write_text(json.dumps(rows))
    viewer.refresh(trace)
    pane = viewer.active_chip
    chip, nav = pane.chip_map, pane.navigation
    assert nav.mode.currentText() == "Transfer" and pane.transfer.maximum() == 4
    nav.mode.setCurrentIndex(nav.mode.findData("flow"))
    assert pane.transfer.maximum() == 3
    pane.tx_next.click()
    assert [t.timestamp for t in chip.transfers] == [10, 19]
    assert "2 commands" in pane.flow.text()
    assert chip.map_data.pairs[(0, 0), (1, 1), 0]["bytes"] == 64
    pane.tx_next.click()
    assert len(chip.transfers) == 1 and chip.transfers[0].noc == 1
    pane.tx_all.click()
    assert len(chip.transfers) == 4
    pane.network.setCurrentIndex(pane.network.findData(0))
    assert pane.transfer.maximum() == 1 and len(chip.transfers) == 2
    pane.pick_link(Link(0, (0, 0), (1, 0)))
    assert chip.flow_index == 0 and pane.transfer.value() == 1
    pane.tx_all.click()
    assert chip.flow_index is None and chip.selected_link is not None
    nav.mode.setCurrentIndex(nav.mode.findData("transfer"))
    assert pane.transfer.maximum() == 2
    pane.tx_next.click()
    assert len(chip.transfers) == 1


def test_pinned_flow_scrubber_and_inspector_stay_in_sync(trace, viewer):
    path = next((trace / "traces/noc").glob("noc_trace*.json"))
    rows = json.loads(path.read_text())
    rows[1:1] = [dict(rows[2], dx=2, dy=0, timestamp=t) for t in (12, 14)]
    path.write_text(json.dumps(rows))
    viewer.refresh(trace)
    pane = viewer.active_chip
    chip, nav = pane.chip_map, pane.navigation
    link = Link(0, (1, 0), (1, 1))
    pane.pick_link(link)
    nav.mode.setCurrentIndex(nav.mode.findData("flow"))
    assert nav.slider.maximum() == 2 and nav.slider.value() == 1
    assert len(chip.transfers) == 2 and chip.flow_index == 0
    nav.next.click()
    assert chip.flow_index == 1 and chip.transfers[0].source == (0, 0)
    pane.select_flow(0)
    assert nav.slider.value() == 1
    nav.show_all.click()
    assert len(chip.transfers) == 3 and chip.flow_index is None
    assert chip.selected_link == link and chip.map_data.links[link]["bytes"] == 96
    assert pane.link_history[0] == 96


def test_time_navigation_and_playback(viewer):
    pane = viewer.active_chip
    chip, nav = pane.chip_map, pane.navigation
    nav.mode.setCurrentIndex(nav.mode.findData("time"))
    nav.window_ticks.setValue(5)
    assert nav.time_bar.isVisible() and nav.slider.maximum() == 3
    assert len(chip.transfers) == 2 and not nav.timer.isActive()
    nav.play.click()
    assert nav.timer.isActive() and nav.slider.value() == 1
    assert chip.issue_window == (10, 15) and len(chip.transfers) == 1
    assert chip.map_data.links[Link(0, (0, 0), (1, 0))]["bytes_per_tick"] == 1.6
    nav.speed.setCurrentIndex(nav.speed.findData(2.0))
    assert nav.timer.interval() == 125
    nav.timer.timeout.emit()
    assert chip.transfers == [] and "0 commands" in pane.flow.text()
    assert "Issue ticks 15–19" in viewer.core_info.toPlainText()
    nav.timer.timeout.emit()
    assert not nav.timer.isActive() and nav.play.text() == "Play"
    assert [t.timestamp for t in chip.transfers] == [20]
    nav.window_ticks.setValue(10)
    assert nav.slider.value() == 2 and chip.issue_window == (20, 21)
    nav.play.click()
    assert nav.timer.isActive() and nav.slider.value() == 1
    nav.show_all.click()
    assert not nav.timer.isActive() and len(chip.transfers) == 2
    nav.play.click()
    viewer.next.click()
    assert not nav.timer.isActive() and nav.slider.maximum() == 0
    assert not nav.play.isEnabled() and not chip.transfers
    viewer.prev.click()
    nav.play.click()
    nav.mode.setCurrentIndex(nav.mode.findData("flow"))
    assert not nav.timer.isActive() and nav.time_bar.isHidden()
