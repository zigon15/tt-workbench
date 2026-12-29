"""TT-NPE cache and reconciliation tests; no compiler or simulator installation required."""

import json
import os
import shutil
from pathlib import Path
from zipfile import ZipFile

import pytest

from tt_topology import Topology
from tt_trace.artifacts import load, save
from tt_trace.npe import simulation
from tt_trace.npe.timeline import commands, read_timeline, reconcile

SOC = {
    "arch_name": "BLACKHOLE",
    "grid": {"x_size": 3, "y_size": 2},
    "functional_workers": ["1-1", "2-1"],
    "dram": [["0-0", "0-1"]],
}
BASE = {"src_device_id": 0, "run_host_id": 11, "sx": 1, "sy": 1, "proc": "BRISC", "noc": "NOC_1"}
ROWS = [
    dict(BASE, zone="BRISC-KERNEL", zone_phase="ZONE_START", timestamp=100),
    dict(BASE, type="WRITE_", dx=0, dy=1, num_bytes=32, timestamp=110),
    dict(BASE, zone="BRISC-KERNEL", zone_phase="ZONE_END", timestamp=165),
]


def native():
    return {
        "common_info": {
            "version": "1.0.0",
            "arch": "blackhole",
            "cycles_per_timestep": 32,
            "congestion_model_name": "fast",
            "num_cols": 3,
            "num_rows": 2,
        },
        "noc_transfers": [
            {
                "id": 0,
                "src": [0, 1, 1],
                "dst": [[0, 1, 0]],
                "total_bytes": 32,
                "start_cycle": 41,
                "end_cycle": 52,
                "noc_event_type": "WRITE_",
                "route": [{"noc_type": "NOC1", "links": [[0, 1, 1, "NOC1_WEST"]]}],
            }
        ],
        "timestep_data": [
            {"start_cycle": 0, "end_cycle": 32, "active_transfers": [], "link_demand": []},
            {
                "start_cycle": 32,
                "end_cycle": 64,
                "active_transfers": [0],
                "link_demand": [[0, 1, 1, "NOC1_WEST", 11], [0, 1, 1, "NOC1_IN", 12]],
            },
            {"start_cycle": 0, "end_cycle": 0, "active_transfers": [], "link_demand": []},
        ],
    }


@pytest.fixture
def capture(tmp_path, monkeypatch):
    run = tmp_path / "trial"
    for sub in ("reports", "inputs", "traces/noc"):
        (run / sub).mkdir(parents=True)
    save(run / "manifest.json", {"backend": "ttsim", "format": 2})
    save(run / "inputs/soc_descriptor.yaml", SOC)
    save(
        run / "reports/events.json",
        [
            {"id": "first", "step": 0, "device": 0, "dispatch_id": 11},
            {"id": "missing", "step": 1, "device": 0, "dispatch_id": 12},
        ],
    )
    save(run / "traces/noc/noc_trace_dev0_ID11.json", [*ROWS, dict(ROWS[1], run_host_id=12)])
    monkeypatch.setattr(simulation, "check", lambda: None)
    return run


def test_stateful_commands_require_matching_issuer_and_network():
    chip = Topology(SOC)
    state = dict(ROWS[1], type="READ_SET_STATE")
    use = dict(BASE, type="READ_WITH_STATE", timestamp=111, num_bytes=0)
    (transfer,) = commands([state, use], chip)
    assert transfer.source == (0, 1) and transfer.destinations == ((1, 1),)
    assert transfer.size == 32
    for change in ({"sx": 2}, {"noc": "NOC_0"}, {"proc": "NCRISC"}, {"timestamp": 109}):
        with pytest.raises(ValueError, match="SET_STATE"):
            commands([state, dict(use, **change)], chip)


@pytest.mark.parametrize("simulate", [False, True])
def test_recorded_intervals_need_no_estimator_timeline(capture, tmp_path, simulate):
    path = next((capture / "traces/noc").glob("*.json"))

    def analyse(rows):
        save(path, rows)
        return simulation.analyse(capture, step=0, cache=tmp_path / "cache", simulate=simulate)

    report = analyse([ROWS[0], ROWS[-1]])
    assert report["completed"] == 0 and report["recorded_only"] == 1
    (row,) = report["dispatches"]
    assert row["recorded_only"] == "kernel" and row["trace_origin_tick"] == 100
    assert row["end_cycle"] == 65 and "timeline" not in row and "error" not in row
    cb = dict(BASE, cb_event="push", timestamp=171, address=20, bytes=32, cb_index=1)
    (row,) = analyse([ROWS[0], ROWS[-1], cb])["dispatches"]
    assert row["recorded_only"] == "cb" and row["end_cycle"] == 71
    for invalid in ([], [ROWS[0]], [ROWS[0], cb], [ROWS[0], ROWS[0], ROWS[-1]]):
        report = analyse(invalid)
        assert report["recorded_only"] == 0 and "error" in report["dispatches"][0]


def test_reject_clipped_time_and_route_or_payload_differences():
    chip = Topology(SOC)
    expected = commands(ROWS, chip)
    data = native()
    data["timestep_data"].pop(1)
    with pytest.raises(ValueError, match="coverage"):
        reconcile(data, chip, expected, 32)
    for key, value in (("total_bytes", 64), ("dst", [[0, 1, 2]]), ("id", 1)):
        data = native()
        data["noc_transfers"][0][key] = value
        with pytest.raises(ValueError, match="differ"):
            reconcile(data, chip, expected, 32)
    data = native()
    data["noc_transfers"][0]["route"][0]["links"] = []
    with pytest.raises(ValueError, match="routes differ"):
        reconcile(data, chip, expected, 32)


def test_cancellation_keeps_incomplete_results_out_of_cache(capture, tmp_path, monkeypatch):
    def cancelled(folder, cycles, stop):
        save(folder / "native.json", native())
        raise KeyboardInterrupt

    monkeypatch.setattr(simulation, "_simulate", cancelled)
    cache = tmp_path / "cache"
    with pytest.raises(KeyboardInterrupt):
        simulation.analyse(capture, simulate=True, cache=cache)
    assert not list(cache.rglob("*.json"))
    assert simulation.analyse(capture, cache=cache)["completed"] == 0


@pytest.mark.skipif(not shutil.which("zstd"), reason="optional TT-NPE zstd tool")
def test_cache_archived_raw_partial_and_invalidation(capture, tmp_path, monkeypatch):
    cache = tmp_path / "cache"
    original = {p: p.read_bytes() for p in capture.rglob("*") if p.is_file()}
    calls = []

    def simulate(folder, cycles, cancelled):
        assert load(folder / "trace.json") == ROWS
        assert load(folder / "soc_descriptor.yaml") == SOC
        calls.append(cycles)
        save(folder / "native.json", native())

    monkeypatch.setattr(simulation, "_simulate", simulate)
    report = simulation.analyse(capture, simulate=True, cache=cache)
    assert report["completed"] == 1 and report["selected"] == 2
    ok, missing = report["dispatches"]
    assert "No matching NoC" in missing["error"]
    assert ok["trace_origin_tick"] == 100 and ok["timesteps"] == 2 and not ok["cached"]
    timeline = Path(ok["timeline"])
    data = read_timeline(timeline)
    assert len(data["frames"]) == 2
    assert data["frames"][1]["peak_link_bytes_per_cycle"] == 11
    assert data["transfers"][0]["issue_tick"] == 110
    assert {p: p.read_bytes() for p in capture.rglob("*") if p.is_file()} == original
    assert simulation.analyse(capture, step=0, cache=cache)["dispatches"][0]["cached"]
    assert not simulation.analyse(capture, cycles=8, cache=cache)["completed"]
    trace = next((capture / "traces/noc").glob("*.json"))
    save(trace, ROWS[:-1])
    assert not simulation.analyse(capture, dispatch=11, cache=cache)["completed"]
    with ZipFile(capture / "reports/measurements.zip", "w") as archive:
        archive.writestr("noc/" + trace.name, original[trace])
        archive.writestr("noc/noc_trace_dev0_ID12.json", "invalid unrelated trace")
    trace.unlink()
    save(capture / "manifest.json", {"backend": "ttsim", "archive": {"version": 1}})
    assert simulation.analyse(capture, cache=cache, simulate=True, step=0)["completed"] == 1
    filtered = simulation.analyse(capture, cache=cache, event_ids={"first"})
    assert filtered["selected"] == filtered["cached"] == 1
    with pytest.raises(ValueError, match="No device dispatches"):
        simulation.analyse(capture, cache=cache, event_ids=set())
    assert calls == [32]
    timeline.write_bytes(b"corrupt")
    assert simulation.analyse(capture, step=0, cache=cache)["completed"] == 0
    assert simulation.analyse(capture, step=0, cache=cache, simulate=True)["completed"] == 1
    assert calls == [32, 32]
    (capture / "inputs/soc_descriptor.yaml").write_text(json.dumps(dict(SOC, worker_l1_size=64)))
    assert not simulation.analyse(capture, step=0, cache=cache)["completed"]


@pytest.mark.skipif(not shutil.which("zstd"), reason="optional TT-NPE zstd tool")
def test_quick_push_profiler_zones_do_not_break_ingest(capture, tmp_path, monkeypatch):
    path = next((capture / "traces/noc").glob("*.json"))
    flush = dict(ROWS[0], zone="PROFILER-NOC-QUICK-PUSH", timestamp=110)
    cb = dict(BASE, cb_event="reserve", timestamp=104, address=20, bytes=32, cb_index=1)
    kernel = [
        ROWS[0],
        dict(ROWS[0], zone="nested", timestamp=105),
        ROWS[1],
        dict(ROWS[-1], zone="nested", timestamp=115),
        ROWS[-1],
    ]
    records = [*kernel[:2], cb, flush, *kernel[2:]]
    save(path, records)

    def simulate(folder, cycles, cancelled):
        assert load(folder / "trace.json") == kernel
        save(folder / "native.json", native())

    monkeypatch.setattr(simulation, "_simulate", simulate)
    report = simulation.analyse(capture, cache=tmp_path / "cache", simulate=True, step=0)
    assert report["completed"] == 1
    assert report["dispatches"][0]["ignored_profiler_markers"] == 1
    assert load(path) == records


@pytest.mark.skipif(not os.getenv("TEST_NPE_NATIVE"), reason="requires the pinned TT-NPE build")
def test_torus_multicast_wrap_and_nonworker_columns(tmp_path):
    """Exercise both NoCs through the real offline estimator on the saved Blackhole grid."""
    for folder in ("inputs", "traces/noc", "reports"):
        (tmp_path / folder).mkdir(parents=True)
    shutil.copyfile(os.environ["TEST_NPE_NATIVE"], tmp_path / "inputs/soc_descriptor.yaml")
    save(tmp_path / "manifest.json", {"format": 2, "backend": "ttsim"})
    save(tmp_path / "reports/events.json", [{"id": "e", "device": 0, "dispatch_id": 11, "step": 0}])
    base = dict(BASE, sx=1, sy=2)
    save(
        tmp_path / "traces/noc/noc_trace_dev0_ID11.json",
        [
            dict(base, timestamp=1, zone="BRISC-KERNEL", zone_phase="ZONE_START"),
            dict(
                base,
                timestamp=100,
                type="WRITE_MULTICAST",
                num_bytes=2048,
                mcast_start_x=15,
                mcast_start_y=3,
                mcast_end_x=1,
                mcast_end_y=2,
            ),
            dict(
                base,
                timestamp=600,
                type="WRITE_MULTICAST",
                noc="NOC_0",
                num_bytes=2048,
                mcast_start_x=1,
                mcast_start_y=2,
                mcast_end_x=15,
                mcast_end_y=4,
            ),
            dict(base, timestamp=2000, zone="BRISC-KERNEL", zone_phase="ZONE_END"),
        ],
    )
    report = simulation.analyse(tmp_path, cache=tmp_path / "cache", simulate=True)
    assert report["completed"] == 1, report
    assert report["dispatches"][0]["matched_routes"] == 2
