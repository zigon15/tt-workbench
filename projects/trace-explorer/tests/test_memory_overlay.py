"""Dispatch snapshots remain independent of the selected packet window."""

import csv
import json
import os
from io import StringIO
from pathlib import Path
from zipfile import ZipFile

import pytest
from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QImage, QPainter
from PySide6.QtTest import QTest

from tt_explorer.chip.liquid import CORE_RADIUS
from tt_explorer.chip.memory import gutters, reservoir
from tt_explorer.exports.performance import export_run
from tt_explorer.ui.style import TEAL
from tt_explorer.window import Viewer
from tt_memory.occupancy import Usage


def test_sram_disk_is_centred_and_fills_core(app):
    def image(used, boundary=False):
        result = QImage(100, 100, QImage.Format.Format_RGB32)
        result.fill(0)
        p = QPainter(result)
        reservoir(p, QPointF(50, 50), CORE_RADIUS * 100, Usage(used, 100), TEAL, boundary=boundary)
        p.end()
        return result

    empty, quarter, full = image(0), image(25), image(100)
    assert image(25, boundary=True).pixel(50, 50) == empty.pixel(50, 50)
    for x, y in ((50, 36), (50, 64), (36, 50), (64, 50)):
        assert quarter.pixel(x, y) != empty.pixel(x, y)
    for x, y in ((50, 19), (50, 81), (19, 50), (81, 50)):
        assert full.pixel(x, y) != empty.pixel(x, y)


def test_memory_selection_and_export(viewer, trace, app, tmp_path):
    assert not viewer.active_chip.memory.isEnabled()
    folder = trace / "traces/metal"
    folder.mkdir()
    sample = {
        "version": 1,
        "device": 0,
        "mesh": 1,
        "dispatch_id": 11,
        "l1": [[1, 1, 700000, 86432, 0], [2, 1, 0, 0, 0]],
        "dram": [[0, 1, 2139095040]],
    }
    (folder / "memory.jsonl").write_text(json.dumps(sample) + "\n")
    viewer.refresh(trace)
    viewer.seek(0)
    app.processEvents()
    pane = viewer.active_chip
    view = pane.chip_map
    assert pane.memory.isEnabled() and view.show_memory
    assert view.memory.fullest == (50.0, 50.0)
    assert view.map_data.tiles[1, 1]["l1_bytes"] == 786432
    pane.pick_core((1, 1))
    assert "Local circular buffers" in viewer.core_info.toPlainText()
    assert "786,432 B" in viewer.core_info.toPlainText()
    assert "2/2 cores" in viewer.inspector.memory.toPlainText()
    ((channel, point, center),) = gutters(view.chip, view.layout_grid())
    assert channel == 0
    QTest.mouseClick(view, Qt.MouseButton.LeftButton, pos=center.toPoint())
    assert view.selected == point
    assert "2,139,095,040 B" in viewer.core_info.toPlainText()
    pane.npe.click()
    assert pane.player.map.memory is view.memory
    assert pane.player.map.show_memory
    pane.memory.click()
    assert not view.show_memory and not pane.player.map.show_memory
    pane.memory.click()
    viewer.seek(1)
    assert not pane.player.map.memory.located
    assert "unavailable" in pane.memory_label.full
    pane.npe.click()
    assert not view.memory.located
    for indices, expected in ((None, 6), ([0], 3), ([1], 3)):
        dest = tmp_path / "export.zip"
        export_run(viewer.run, dest, indices)
        with ZipFile(dest) as archive:
            rows = json.loads(archive.read("report.json"))["occupancy"]
            raw = list(csv.DictReader(StringIO(archive.read("occupancy.csv").decode())))
        assert len(rows) == len(raw) == expected
        for record, line in zip(rows, raw, strict=True):
            assert record.keys() == line.keys()
            for key, v in record.items():
                if isinstance(v, list):
                    assert json.loads(line[key]) == v
                else:
                    assert line[key] == ("" if v is None else str(v))
            if record["event_id"] == "e1":
                assert record["tracked_bytes"] is record["occupancy_pct"] is None
            elif record["space"] == "DRAM":
                assert record["occupancy_pct"] == 50 and record["channel"] == 0
            else:
                assert record["tracked_bytes"] == (786432 if record["xy"] == [1, 1] else 0)


@pytest.mark.skipif(
    not os.getenv("TEST_OCCUPANCY"), reason="requires a saved spatial memory capture"
)
def test_physical_dispatch_playback(app, tmp_path):
    """Check real sidecars even when NPE rejects an individual route."""
    path = Path(os.environ["TEST_OCCUPANCY"]).resolve()
    viewer = Viewer(path.parents[1], path, view="chip")
    viewer.resize(1650, 1170)
    viewer.show()
    app.processEvents()
    pane = viewer.active_chip
    player = pane.player
    try:
        pane.npe.click()
        player.scope.setCurrentIndex(1)
        player.load.click()
        assert player.worker.wait(30000)
        app.processEvents()
        assert player.calls.count() == len(viewer.run.events)
        assert not viewer.run.occupancy.rejected
        totals = []
        for i in reversed(range(player.calls.count())):
            player.calls.setCurrentIndex(i)
            snapshot = player.map.memory
            event = viewer.selection.event
            assert snapshot is viewer.run.occupancy.samples[event["device"], event["dispatch_id"]]
            assert snapshot.mesh not in viewer.run.meta.get("mock_meshes", [])
            assert snapshot.source == "reservation" and snapshot.cores and snapshot.channels
            assert all(
                0 <= item.percent <= 100
                for item in (*snapshot.cores.values(), *snapshot.channels.values())
            )
            totals.append(snapshot.fullest)
            if player.map.dispatch and player.map.dispatch.packets:
                player.transaction(1)
                assert player.map.memory is snapshot
        assert len(set(totals)) > 1
        player.peak.click()
        assert player.worker.wait(30000)
        app.processEvents()
        assert player.peaks
        app.processEvents()
        assert viewer.grab().save(str(tmp_path / "occupancy.png"))
    finally:
        viewer.close()
