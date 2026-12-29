import json
from zipfile import ZipFile

import pytest
from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest

from tt_explorer.analysis.data import Run
from tt_explorer.chip.flows import Routes
from tt_explorer.chip.links import hit_link, lane_segments, pulse_position
from tt_explorer.exports.performance import export_run
from tt_explorer.ui.formatting import rate_text
from tt_topology import Link, payload_route
from tt_trace.noc import Traffic, Transfer, summarize
from tt_trace.traffic import (
    distance,
    group_flows,
    measure,
)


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


def test_streamed_report_combines_files_and_preserves_event_order(trace):
    from profiler.report import write_traffic

    run = Run(trace)
    events = run.events
    expected = summarize(trace, events)
    path = next((trace / "traces/noc").glob("noc_trace*.json"))
    rows = json.loads(path.read_text())
    other = path.with_name("noc_trace_dev0_second_ID11.json")
    path.write_text(json.dumps(rows[:2]))
    other.write_text(json.dumps(rows[2:]))
    assert summarize(trace, events) == expected
    duplicate = {**events[0], "id": "repeated"}
    selected = [duplicate, *events]
    summary = write_traffic(trace, selected)
    saved = json.loads((trace / "reports/noc.json").read_text())
    assert saved == json.loads(json.dumps(summarize(trace, selected)))
    assert [r["event_id"] for r in summary] == ["repeated", events[0]["id"]]
    for row, full in zip(summary, saved, strict=True):
        assert "modeled_links" not in row and "sources" not in row
        assert row == {k: full[k] for k in row}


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
