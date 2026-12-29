import csv
import json
from io import StringIO
from zipfile import ZipFile

import pytest
from PySide6.QtCore import QPoint, QPointF, Qt
from PySide6.QtGui import QWheelEvent
from PySide6.QtTest import QTest

from tt_explorer.analysis.data import Run
from tt_explorer.chip.controls import ARROWS, HEAT, MapControls
from tt_explorer.chip.heatmap import BORDER, PITCH, compare_field, heat_field
from tt_explorer.exports.performance import export_run
from tt_explorer.ui.controls import combo
from tt_explorer.window import Viewer
from tt_topology import Link
from tt_trace.traffic import (
    METRICS,
    NOC_TILE_METRICS,
    TILE_METRICS,
    distance,
)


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


def test_demand_above_capacity_uses_busiest_link(trace, app):
    path = next((trace / "traces/noc").glob("noc_trace*.json"))
    rows = json.loads(path.read_text())
    # Two routes share (1, 0) → (1, 1). Their combined load is 514 B in 20 ticks.
    rows.insert(1, dict(rows[2], dx=1, dy=0, num_bytes=482))
    path.write_text(json.dumps(rows))
    viewer = Viewer(trace.parents[1], trace, view="chip", link_capacity=10)
    try:
        pane = viewer.active_chip
        opts = pane.map_controls
        opts.heat_mode.setCurrentIndex(opts.heat_mode.findData("dual"))
        assert opts.heat.currentText() == "Estimated link demand"
        assert opts.peaks.peaks[0] == pytest.approx(257)
        tip = opts.peaks.toolTip()
        assert "257% (2.57× capacity)" in tip
        assert "514 B ÷ 20 ticks = 25.7 B/tick" in tip and "10 B/tick per directed link" in tip
        assert not opts.tooltips.isChecked()
        pane.pick_link(Link(0, (1, 0), (1, 1)))
        pane.select_flow(None)
        assert "257% (2.57× capacity)" in pane.chip_map.description()
        pane.pick_link(None)
        pane.map_mode.setCurrentIndex(pane.map_mode.findData("endpoints"))
        text = pane.chip_map.pair_demand(((0, 0), (1, 1), 0))
        assert "Busiest link" in text and "514 B ÷ 20 ticks" in text
    finally:
        viewer.close()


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
                key = f"noc{noc}_peak_demand_ratio"
                ratio = value / 100 if value is not None else None
                assert report["operations"][pos][key] == ratio
                assert operations[pos][key] == ("" if ratio is None else str(ratio))

            def selected(table, event=event):
                return [r for r in report[table] if r["event_id"] == event]

            for index, (f, row) in enumerate(
                zip(chip.overview.flows, selected("flows"), strict=True)
            ):
                assert row["flow_index"] == index
                assert row["first_tick"] == f.commands[0].timestamp
                assert row["last_tick"] == f.commands[-1].timestamp
                assert row["source"] == list(f.source)
                assert row["destinations"] == list(map(list, f.targets))
                assert row["noc"] == f.noc and row["direction"] == f.direction
                assert row["commands"] == len(f.commands) and row["bytes"] == f.size
                assert row["route_hops"] == f.route_hops
            for t, row in zip(chip.transfers, selected("transfers"), strict=True):
                assert t in chip.overview.flows[row["flow_index"]].commands
                assert row["timestamp"] == t.timestamp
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
                    pct = row["pressure_pct"]
                    assert row["demand_ratio"] == (pct / 100 if pct is not None else None)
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
        "tooltips": False,
        "direction": "both",
        "depth": 1,
        "progressive": True,
        "delay": 2.0,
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
