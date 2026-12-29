"""Playback positions and image checks use the same physical topology as the map."""

from time import perf_counter

import pytest
from PySide6.QtCore import QPointF
from PySide6.QtGui import QColor, QImage, QPainter

from tt_explorer.chip.demand import DemandMap
from tt_explorer.chip.liquid import Fluid, field, paint_liquid, positions, recent
from tt_explorer.chip.memory import paint_resident
from tt_explorer.chip.playback import Dispatch, Focus, Packet, Step
from tt_explorer.chip.residency import Residency
from tt_explorer.ui.style import TEAL
from tt_topology import Link, Topology


def test_step_cursor_preserves_missing_boundaries_and_long_offsets():
    step = Step([{"end_cycle": 11}, {"error": "absent"}, {"end_cycle": 2**36}])
    assert step.locate(10.75) == (0, 10.75)
    assert step.stop_before_gap(10, 800) == 11
    assert step.locate(11) == (1, 0)
    assert step.locate(12) == (2, 0)
    assert step.locate(step.count - 1) == (2, 2**36 - 1)


@pytest.fixture
def traffic(monkeypatch):
    chip = Topology(
        {
            "arch_name": "BLACKHOLE",
            "grid": {"x_size": 9, "y_size": 5},
            "functional_workers": [f"{x}-{y}" for x in range(1, 9) for y in range(5)],
            "dram": [["0-1", "0-2"], ["0-3", "0-4"]],
        }
    )
    transfers = [
        {
            "id": i,
            "src": [0, 1, 0],
            "dst": [[0, 3, 3], [0, 1, 7], [0, 3, 7]],
            "start_cycle": start,
            "end_cycle": start + 120,
            "total_bytes": 4096,
            "issue_tick": 111 + start,
            "route": [{"noc_type": "NOC0"}],
        }
        for i, start in enumerate((0, 36, 72))
    ]
    frames = []
    for start in range(0, 320, 8):
        active = [
            t["id"] for t in transfers if t["start_cycle"] < start + 8 and start < t["end_cycle"]
        ]
        rate = len(active) * 25
        samples = [[0, 1, x, "NOC0_EAST", rate] for x in range(7)] if active else []
        if active:
            samples.extend([0, y, x, "NOC0_SOUTH", rate] for x in (3, 7) for y in (1, 2))
        frames.append(
            {
                "start_cycle": start,
                "end_cycle": start + 8,
                "active_transfers": active,
                "link_demand": samples,
                "peak_link_bytes_per_cycle": rate,
                "active_count": len(active),
            }
        )
    monkeypatch.setattr(
        "tt_explorer.chip.playback.read_timeline",
        lambda _: {"frames": frames, "transfers": transfers},
    )
    return Dispatch(chip, "fixture")


def test_multicast_trunk_pins_and_peak(traffic):
    packet = traffic.packets[0]
    assert len(packet.hops) == 11
    assert len(packet.levels[2]) == 1 and len(packet.levels[3]) == 2
    assert list(traffic.peaks()) == [(75, 75)]
    assert traffic.transaction(36, -1) == 0 and traffic.transaction(36, 1) == 72
    traffic.filter(Focus(tile=(0, 2)))
    assert traffic.active(9) and list(traffic.peaks()) == [(75, 75)]
    traffic.filter(Focus(hop=Link(0, (3, 1), (3, 2))))
    assert list(traffic.peaks()) == [(75, 75)]
    traffic.filter(Focus(noc=1))
    assert not traffic.active(9) and not list(traffic.peaks())
    assert not list(recent(traffic, 90, 120))


def test_short_and_intermediate_multicast_branches_merge(traffic):
    packet = traffic.packets[0]
    grid = 0, 0, 40
    assert len(list(positions(packet, 0.1, grid, traffic.chip))) == 1
    # The shallow receiver has its own copy while the trunk continues.
    midway = list(positions(packet, 0.60, grid, traffic.chip))
    assert len(midway) == 2
    assert midway[1][0].x() < 140 and midway[1][0].y() > 140
    landed = list(positions(packet, 1, grid, traffic.chip))
    assert all(c == QColor(TEAL) for _, _, c in landed)
    assert [pos for pos, _, _ in landed] == [QPointF(140, 140), QPointF(300, 60), QPointF(300, 140)]


def test_multicast_handoff_keeps_every_receiver_filled(traffic):
    chip = traffic.chip
    chip.l1 = 1572864
    packet = traffic.packets[0]
    # Isolate the first multicast and remove trails to compare the incoming
    # drops with the first frame drawn entirely from the residency history.
    traffic.visible = {0: packet}
    history = Residency(
        chip,
        [
            {
                "src": [0, 1, 0],
                "dst": [[0, y, x] for x, y in packet.targets],
                "issue_tick": 111,
                "end_cycle": packet.end,
                "total_bytes": packet.size,
            }
        ],
        None,
        111,
    )
    fluid = Fluid(l1_gain=chip.l1 / packet.size, persistence=0)
    grid = 0, 0, 40

    def image(cycle):
        frame = QImage(360, 200, QImage.Format.Format_RGB32)
        frame.fill(0)
        painter = QPainter(frame)
        paint_resident(painter, grid, chip, history.levels(cycle), fluid)
        paint_liquid(painter, grid, traffic, cycle, fluid)
        painter.end()
        return frame

    before, incoming, settled = image(0), image(packet.end - 0.001), image(packet.end)
    for x, y in packet.targets:
        # Full disk radius is 13.2 px, just inside the 13.6 px half-tile.
        point = x * 40 + 31, y * 40 + 20
        assert before.pixel(*point) != settled.pixel(*point)
        assert incoming.pixel(*point) == settled.pixel(*point)


@pytest.mark.parametrize("noc,src,dst", [(0, 8, 0), (1, 0, 8)])
def test_wrap_starts_and_ends_at_tile_centres(traffic, noc, src, dst):
    packet = Packet(
        traffic.chip,
        {
            "id": 1,
            "src": [0, 1, src],
            "dst": [[0, 1, dst]],
            "start_cycle": 10,
            "end_cycle": 50,
            "total_bytes": 32,
            "issue_tick": 0,
            "route": [{"noc_type": f"NOC{noc}"}],
        },
    )

    def point(t):
        ((pos, _, _),) = positions(packet, t, (0, 0, 40), traffic.chip)
        return pos

    assert point(0) == QPointF(src * 40 + 20, 60)
    assert point(1) == QPointF(dst * 40 + 20, 60)
    for i in range(101):
        assert not 40 < point(i / 100).x() < 320


def test_liquid_seek_fade_and_settings(traffic):
    def sample(cycle, **settings):
        return next(field(traffic, cycle, Fluid(**settings), 40), None)

    before = sample(55)
    assert before != sample(95)
    assert sample(55) == before
    assert sample(55, glow=0).colorTable() != before.colorTable()
    assert sample(55, viscosity=0) != before
    assert sample(55, thickness=140) != before
    assert sample(206, persistence=0) is None
    assert sample(206, persistence=60) is not None
    assert sample(290) is None


def test_render_liquid_map(app, traffic, tmp_path):
    view = DemandMap()
    view.chip = traffic.chip
    view.resize(780, 450)
    view.show()
    app.processEvents()
    try:
        sheet = QImage(1560, 900, QImage.Format.Format_RGB32)
        for i, cycle in enumerate((10, 53, 112, 211)):
            view.present(traffic, cycle)
            image = view.grab().toImage()
            p = QPainter(sheet)
            p.drawImage(i % 2 * 780, i // 2 * 450, image)
            p.end()
        assert sheet.save(str(tmp_path / "liquid.png"))
        start = perf_counter()
        for cycle in range(60, 120):
            view.present(traffic, cycle)
            view.repaint()
        print(
            f"Liquid map, 60 synthetic frames: {(perf_counter() - start) * 1000 / 60:.2f} ms/frame"
        )
    finally:
        view.close()


def test_dense_two_fabric_render(monkeypatch, app):
    """All 140 synthetic senders inject together, with a wrap on each NoC."""
    chip = Topology(
        {
            "arch_name": "BLACKHOLE",
            "grid": {"x_size": 17, "y_size": 12},
            "functional_workers": [f"{x}-{y}" for x in range(1, 15) for y in range(1, 11)],
            "dram": [["0-0", "0-11"]],
        }
    )
    transfers = []
    for i, (x, y) in enumerate(p for p in chip.tiles if p not in chip.bank):
        transfers.append(
            {
                "id": i,
                "src": [0, y, x],
                "dst": [[0, 11 if i % 2 else 0, 0]],
                "start_cycle": 0,
                "end_cycle": 128,
                "total_bytes": 2048,
                "issue_tick": 25,
                "route": [{"noc_type": f"NOC{i % 2}"}],
            }
        )
    frame = {
        "start_cycle": 0,
        "end_cycle": 128,
        "active_transfers": list(range(len(transfers))),
        "active_count": len(transfers),
        "link_demand": [
            [0, y, x, name, 48]
            for x in range(17)
            for y in range(12)
            for name in ("NOC0_EAST", "NOC0_SOUTH", "NOC1_NORTH", "NOC1_WEST")
        ],
    }
    monkeypatch.setattr(
        "tt_explorer.chip.playback.read_timeline",
        lambda _: {"frames": [frame], "transfers": transfers},
    )
    dispatch = Dispatch(chip, "fixture")
    assert {h.noc for h in dispatch.hops if h.wraps} == {0, 1}
    view = DemandMap()
    view.chip = chip
    view.resize(900, 660)
    view.show()
    app.processEvents()
    try:
        view.present(dispatch, 80)
        before = view.grab().toImage()
        start = perf_counter()
        for cycle in range(81, 101):
            view.present(dispatch, cycle)
            view.repaint()
        print(
            f"Liquid map, 140 concurrent senders: {(perf_counter() - start) * 1000 / 20:.2f} ms/frame"
        )
        assert view.grab().toImage() != before
    finally:
        view.close()
