import json

import pytest
from PySide6.QtCore import QPoint, Qt
from PySide6.QtGui import QImage
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from tt_explorer import command as cli
from tt_explorer.chip import rate_text
from tt_explorer.data import Document, Run
from tt_explorer.links import hit_link, lane_segments
from tt_explorer.window import Viewer
from tt_memory import allocations, tensor_rows
from tt_topology import Link, payload_route
from tt_trace.cycles import KernelSpan
from tt_trace.noc import Transfer, link_loads, summarize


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


def test_kernel_cycles(profile, viewer):
    assert viewer.run.cycles == [KernelSpan(100, 120), KernelSpan(130, 200)]
    assert "Simulated cycles" in viewer.inspector.info.toPlainText()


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


def test_link_sharing_is_per_flow_and_fabric(trace):
    chip = Run(trace).chip

    def send(source, *targets, network=0):
        return Transfer(source, targets, network, "WRITE_", 32, 10, "BRISC", 0)

    broadcast = send((0, 0), (1, 1), (2, 1))
    # Its branches share a prefix, but the prefix carries the payload only once.
    first = Link(0, (0, 0), (1, 0))
    loads = link_loads(chip, [broadcast, broadcast])
    assert loads[first].size == 64 and not loads[first].shared
    assert len(loads[first].commands) == 2
    crossing = send((1, 0), (1, 1))
    horizontal = send((0, 0), (2, 0))
    opposite = send((1, 0), (0, 0), network=1)
    assert not any(u.shared for u in link_loads(chip, [horizontal, crossing, opposite]).values())
    loads = link_loads(chip, [broadcast, horizontal, opposite])
    assert loads[first].shared and len(loads[first].flows) == 2
    assert loads[first].commands == [broadcast, horizontal]
    assert loads[Link(1, (1, 0), (0, 0))].commands == [opposite]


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
        m = w.chip_map
        shared = Link(0, (1, 0), (1, 1))
        assert m.loads[shared].shared and len(m.loads[shared].commands) == 2
        w.map_mode.setCurrentIndex(w.map_mode.findData("shared"))
        m.repaint()
        assert all(m.loads[hop].shared for hop in m.geometry_by_link)
        a, b = m.geometry_by_link[shared][0]
        QTest.mouseClick(m, Qt.MouseButton.LeftButton, pos=((a + b) / 2).toPoint())
        assert m.selected_link == shared
        assert len(w.commands) == 2 and w.timeline.values == [3.2, None]
        assert w.series.currentData() == "noc-link"
        assert "WHO USES THIS LINK?" in w.core_info.toPlainText()
        w.tx_next.click()
        assert len(m.transfers) == 1 and m.loads[shared].size == 64
        w.next.click()
        assert m.selected_link == shared and not w.commands
        w.prev.click()
        assert len(w.commands) == 2
        w.clear_core.click()
        assert m.selected_link is None and len(w.commands) == 3
        assert w.series.currentData() == "noc"
    finally:
        w.close()


def test_viewer_navigation_and_chip(trace, app):
    w = Viewer(trace.parents[1], trace)
    w.show()
    app.processEvents()
    try:
        assert w.tabs.currentWidget() == w.chip_page
        assert len(w.commands) == 2
        assert w.timeline.values == [3.2, None]
        w.pick_core((0, 0), source=True)
        assert len(w.commands) == 1 and w.commands[0].source == (0, 0)
        w.pick_core((0, 1), source=True)
        assert len(w.commands) == 0
        w.clear_core.click()
        w.tx_next.click()
        assert len(w.chip_map.transfers) == 1 and w.chip_map.transfers[0].read
        w.tx_all.click()
        w.network.setCurrentIndex(2)
        assert len(w.commands) == 1 and not w.commands[0].read
        x, y, s = w.chip_map.layout_grid()
        QTest.mouseClick(
            w.chip_map, Qt.MouseButton.LeftButton, pos=QPoint(int(x + s / 2), int(y + 1.5 * s))
        )
        assert "DRAM channel 0" in w.core_info.toPlainText()
        w.clear_core.click()
        w.next.click()
        assert w.timeline.current == 1 and not w.commands
        w.tabs.setCurrentIndex(0)
        w.search.setText("Matmul")
        assert w.indices == [0]
        w.inspect_stage(w.run.stages(0)[0])
        assert "self.conv1" in w.code.toPlainText()
        w.search.setText("missing")
        assert not w.indices and not w.play.isEnabled()
        w.search.clear()
        w.toggle()
        assert w.timer.isActive()
        w.timer.timeout.emit()
        assert w.ops.currentRow() == 1 and not w.timer.isActive()
        w.tabs.setCurrentIndex(1)
        assert w.graph.scene().items()
        area = w.timeline.plot()
        QTest.mouseClick(w.timeline, Qt.MouseButton.LeftButton, pos=area.topLeft().toPoint())
        assert w.ops.currentRow() == 0
    finally:
        w.close()


def test_empty_store_and_cli(tmp_path, app, trace, monkeypatch):
    w = Viewer(tmp_path / "empty")
    assert not w.indices and "No runs" in w.status.text()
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


def test_viewer_snapshot(app, trace, tmp_path):
    image = tmp_path / "chip.png"
    assert cli.main([str(trace), "--view", "chip", "--screenshot", str(image)]) == 0
    assert not QImage(str(image)).isNull()
