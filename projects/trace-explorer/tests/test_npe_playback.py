import csv
import json
import os
from io import StringIO
from pathlib import Path
from zipfile import ZipFile

import pytest
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest

from tt_explorer.chip.memory import gutters
from tt_explorer.exports.performance import export_run
from tt_explorer.window import Viewer
from tt_topology import Link


def test_simulated_playback_and_exports(viewer, app, monkeypatch, tmp_path):
    run = viewer.run
    run.events[1]["step"] = 0
    transfers = [
        {
            "id": 0,
            "command_index": 0,
            "issue_tick": 10,
            "total_bytes": 32,
            "src": [0, 1, 1],
            "dst": [[0, 1, 0]],
            "route": [{"noc_type": "NOC1"}],
            "start_cycle": 36,
            "end_cycle": 60,
        }
    ]
    frames = [
        {
            "start_cycle": 0,
            "end_cycle": 32,
            "active_transfers": [],
            "link_demand": [],
            "active_count": 0,
            "peak_link_bytes_per_cycle": 0,
        },
        {
            "start_cycle": 32,
            "end_cycle": 64,
            "active_transfers": [0],
            "active_count": 1,
            "peak_link_bytes_per_cycle": 13.25,
            "link_demand": [
                [0, 1, 1, "NOC1_WEST", 13.25],
                [0, 1, 1, "NOC1_IN", 15],
            ],
        },
    ]
    requests = []

    def analyse(path, **kwargs):
        requests.append(kwargs)
        rows = [
            {
                "event_id": e["id"],
                "operation": e["operation"],
                "dispatch_id": e["dispatch_id"],
                "first_cycle": 36,
                "end_cycle": 60,
                "trace_origin_tick": 5,
                "timeline": e["id"],
            }
            for e in run.events
        ]
        return {"completed": 2, "selected": 2, "cycles_per_timestep": 32, "dispatches": rows}

    def read(path):
        return {"frames": frames, "transfers": transfers}

    monkeypatch.setattr("tt_trace.npe.simulation.analyse", analyse)
    monkeypatch.setattr("tt_explorer.chip.playback.read_timeline", read)
    monkeypatch.setattr("tt_explorer.exports.performance.read_timeline", read)
    assert viewer.active_chip.npe.isEnabled()
    pane = viewer.active_chip
    pane.chip_map.zoom_at(1.2)
    pane.tx_next.click()
    pane.npe.click()
    player = pane.player
    assert pane.visible_map is player.map and not pane.navigation.isVisible()
    assert player.map.zoom == 1.2
    player.scope.setCurrentIndex(1)
    player.load.click()
    assert player.worker.wait(5000)
    app.processEvents()
    assert requests[0]["step"] == 0 and requests[0]["dispatch"] is None
    assert not requests[0]["simulate"] and requests[0]["event_ids"] == {"e0", "e1"}
    assert player.controls.isEnabled() and player.slider.maximum() == 121
    assert player.slider.value() == 36
    assert player.loop.isChecked() and not player.timer.isActive()
    assert player.settings()["fluid"]["l1_gain"] == 0
    assert player.map.fluid.l1_gain == run.chip.l1 / 32
    assert "full at 32 B" in player.legend.full
    auto_gain = player.map.fluid.l1_gain
    player.simulate.click()
    assert player.worker.wait(5000)
    app.processEvents()
    assert requests[-1]["simulate"] and player.position == 0
    assert player.play.isChecked() and player.timer.isActive()
    player.seek(36)
    hop = Link(1, (1, 1), (0, 1))
    assert player.map.links == {hop: 13.25}
    assert "13.25 B/cycle" in player.detail.text()
    assert "TT-NPE" in viewer.core_info.toPlainText()
    player.map.repaint()
    player.transaction(1)
    assert player.position == 97 and viewer.selection.index == 1
    assert player.map.fluid.l1_gain == auto_gain
    player.transaction(-1)
    assert player.position == 36 and viewer.selection.index == 0
    player.slider.setValue(60)
    assert player.map.levels[0].resident == 32
    assert player.map.levels[0].estimated
    assert player.map.has_gutters and not player.map.show_memory
    assert player.map.fluid.dram_gain > 1
    _, _, center = next(gutters(run.chip, player.map.layout_grid()))
    QTest.mouseClick(player.map, Qt.MouseButton.LeftButton, pos=center.toPoint())
    assert player.map.focus_name() == "DRAM D0"
    assert "Estimated deliveries: 32 B" in viewer.core_info.toPlainText()
    player.clear.click()
    player.knobs["dram_gain"].setValue(1)
    assert player.map.fluid.dram_gain == 1
    assert player.map.levels[0].resident == 32
    player.knobs["l1_gain"].setValue(1)
    assert player.map.fluid.l1_gain == 1
    assert player.settings()["fluid"]["l1_gain"] == 1
    player.play.click()
    assert player.timer.isActive()
    player.speed.setValue(100)
    monkeypatch.setattr("tt_explorer.chip.npe.monotonic", lambda: player.last_time + 0.02)
    player.timer.timeout.emit()
    assert player.calls.currentIndex() == 1 and player.slider.value() == 62
    assert not player.map.links and player.timer.isActive()
    player.slider.setValue(60)
    player.advance(-1)
    assert player.calls.currentIndex() == 0 and player.slider.value() == 59
    assert player.map.links and not player.timer.isActive()
    player.network.setCurrentIndex(1)
    assert not player.map.links
    player.network.setCurrentIndex(0)
    player.map.follow_tile((0, 0))
    assert player.map.links and player.map.focus_name() == "DRAM D0"
    player.map.follow_tile((2, 1))
    assert not player.map.links
    player.map.follow_link(hop)
    assert player.map.links
    assert player.loop.isChecked()
    player.speed.setValue(150)
    player.seek(120)
    player.play.click()
    player.timer.timeout.emit()
    assert player.timer.isActive() and player.position == pytest.approx(1, abs=1e-6)
    player.play.click()
    player.peak.click()
    assert player.worker.wait(5000)
    app.processEvents()
    assert player.position == 47
    player.peak.click()
    assert player.position == 108
    player.loop.setChecked(False)
    player.simulate.click()
    assert player.worker.wait(5000)
    app.processEvents()
    assert player.timer.isActive() and not player.loop.isChecked()
    player.timer.timeout.emit()
    assert player.position == pytest.approx(3, abs=1e-6)
    player.seek(120)
    player.play.click()
    player.timer.timeout.emit()
    assert player.position == 121 and not player.timer.isActive()
    player.knobs["l1_gain"].setValue(0)
    player.style_choice.setCurrentIndex(1)
    player.map.repaint()
    assert not player.map.liquid
    player.knobs["glow"].setValue(15)
    assert player.settings()["fluid"]["glow"] == 15
    player.resolution.setCurrentIndex(2)
    assert not player.controls.isEnabled() and not player.map.links
    pane.npe.click()
    assert pane.visible_map is pane.chip_map and pane.navigation.isVisible()
    assert pane.transfer.value() == 0  # A different dispatch is now selected.
    viewer.seek(0)
    pane.tx_next.click()
    pane.npe.click()
    pane.npe.click()
    assert pane.transfer.value() == 1  # A round trip on the same dispatch keeps its command.
    for indices, ids in ((None, ["e0", "e1"]), ([1], ["e1"])):
        output = tmp_path / "npe.zip"
        export_run(run, output, indices)
        with ZipFile(output) as archive:
            report = json.loads(archive.read("report.json"))
            playback = report["npe_playback"]
            csv_playback = list(csv.DictReader(StringIO(archive.read("npe_playback.csv").decode())))
            assert [r["event_id"] for r in playback[1::2]] == ids
            assert playback[-1]["offset"] == 61
            changes = report["residency"]
            csv_levels = list(csv.DictReader(StringIO(archive.read("residency.csv").decode())))
            assert [c["event_id"] for c in changes if c["action"] == "arrival"] == ids
            for line, change in zip(csv_levels, changes, strict=True):
                assert line["action"] == change["action"]
                assert int(line["cycle"]) == change["cycle"]
                assert int(line["resident"]) == change["resident"]
                expected_gain = 1 if change["channel"] is not None else auto_gain
                assert float(line["area_gain"]) == change["area_gain"] == expected_gain
                assert line["estimated"] == str(change["estimated"])
            assert playback[-1]["pinned_bytes_per_cycle"] == 13.25
            for raw, row in zip(csv_playback, playback, strict=True):
                assert raw["event_id"] == row["event_id"]
                assert json.loads(raw["link"]) == row["link"]
                assert float(raw["peak_link_bytes_per_cycle"]) == row["peak_link_bytes_per_cycle"]
                assert int(raw["active_count"]) == row["active_count"]
            for name, rows in (("npe_frames", frames), ("npe_transfers", transfers)):
                records = list(csv.DictReader(StringIO(archive.read(f"{name}.csv").decode())))
                expected = [
                    dict(event_id=key, cycles_per_timestep=32, trace_origin_tick=5, **row)
                    for key in ids
                    for row in rows
                ]
                assert report[name] == expected
                for raw, row in zip(records, expected, strict=True):
                    for k, v in row.items():
                        if isinstance(v, list):
                            assert json.loads(raw[k]) == v
                        else:
                            assert raw[k] == str(v)


def test_simulation_error_does_not_start_loop(viewer, app, monkeypatch):
    def analyse(path, **kwargs):
        return {
            "completed": 0,
            "selected": 1,
            "cycles_per_timestep": 32,
            "dispatches": [dict(viewer.run.events[0], event_id="e0", error="Missing trace")],
        }

    monkeypatch.setattr("tt_trace.npe.simulation.analyse", analyse)
    viewer.active_chip.npe.click()
    player = viewer.active_chip.player
    player.simulate.click()
    assert player.worker.wait(5000)
    app.processEvents()
    assert "Missing trace" in player.detail.text()
    assert not player.play.isChecked() and not player.timer.isActive()


@pytest.mark.skipif(not os.getenv("TEST_NPE_CACHE"), reason="requires a cached full NoC capture")
def test_saved_step_playback(app, tmp_path):
    """Optional end-to-end check using an existing step, without launching a simulation."""
    path = Path(os.environ["TEST_NPE_CACHE"]).resolve()
    viewer = Viewer(path.parents[1], path, view="chip")
    viewer.resize(1450, 1000)
    viewer.show()
    app.processEvents()
    run = viewer.run
    dispatch = os.getenv("TEST_NPE_DISPATCH")
    if dispatch:
        viewer.seek(next(i for i, e in enumerate(run.events) if e["dispatch_id"] == int(dispatch)))
    pane = viewer.active_chip
    pane.npe.click()
    player = pane.player
    try:
        player.scope.setCurrentIndex(0 if dispatch else 1)
        player.load.click()
        assert player.worker.wait(30000)
        app.processEvents()
        assert player.calls.count() and player.calls.count() == len(player.timeline.histories)
        step = player.context.step
        indices = [i for i, e in enumerate(run.events) if e["step"] == step]
        assert player.calls.count() == (1 if dispatch else len(indices))
        assert not player.timeline.missing
        for index in range(player.calls.count()):
            player.calls.setCurrentIndex(index)
            data = player.map.dispatch
            assert data, player.detail.text()
            if not data.packets:
                assert not data.frames
                row = player.timeline.rows[index]
                if row["recorded_only"] == "cb":
                    assert data.residency.history
                else:
                    assert row["end_cycle"] > 0
                    assert "Recorded kernel interval" in player.detail.text()
                continue
            packet = max(data.packets.values(), key=lambda p: len(p.hops))
            player.seek(player.timeline.offsets[index] + (packet.start + packet.end) / 2)
            player.map.repaint()
            assert data.frames[player.map.index]["active_count"]
            assert viewer.selection.event["id"] == player.timeline.rows[index]["event_id"]
        player.peak.click()
        assert player.worker.wait(30000)
        app.processEvents()
        assert player.peaks
        app.processEvents()
        assert viewer.grab().save(str(tmp_path / "peak.png"))
        assert player.knobs["l1_gain"].value() == 0
        assert player.map.fluid.l1_gain * player.l1_peak == pytest.approx(run.chip.l1)
        player.knobs["l1_gain"].setValue(16)
        app.processEvents()
        assert viewer.grab().save(str(tmp_path / "magnified.png"))
        player.knobs["l1_gain"].setValue(0)
        export_run(run, tmp_path / "step.zip", [viewer.selection.index] if dispatch else indices)
        with ZipFile(tmp_path / "step.zip") as archive:
            data = json.loads(archive.read("report.json"))
            for change in data["residency"]:
                if change["xy"] is not None:
                    assert change["area_gain"] == player.map.fluid.l1_gain
            assert not any(row["error"] for row in data["npe_playback"])
            assert sum(bool(row["recorded_only"]) for row in data["npe_playback"]) == (
                player.calls.count() - len(run.npe_timelines)
            )
            assert len(data["npe_frames"]) == sum(
                r["timesteps"] for r in run.npe_timelines.values()
            )
            assert len(data["npe_transfers"]) == sum(
                r["transfers"] for r in run.npe_timelines.values()
            )
            if any(g.buffer_events for g in run.traffic.values()) and not dispatch:
                assert not any(change["estimated"] for change in data["residency"])
                assert any(c["action"] == "carry" for c in data["residency"])
                for action in ("push", "pop"):
                    assert any(
                        c["action"] == action and c["proc"].startswith("TRISC")
                        for c in data["residency"]
                    )
    finally:
        viewer.close()
