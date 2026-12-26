import json

import pytest
from PySide6.QtWidgets import QApplication

from tt_explorer.window import Viewer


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
