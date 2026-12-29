"""Physical address coverage, lifetime boundaries and the byte scale used by liquid playback."""

import json
from types import SimpleNamespace

import pytest

from tt_explorer.chip.liquid import CORE_RADIUS, radius_for_bytes
from tt_explorer.chip.playback import Step
from tt_explorer.chip.residency import Residency
from tt_memory import Allocation, Pool
from tt_topology import Topology
from tt_trace.noc import Traffic, Transfer, read_traffic, residency_coverage

CHIP = Topology(
    {
        "arch_name": "BLACKHOLE",
        "grid": {"x_size": 3, "y_size": 2},
        "functional_workers": ["1-1", "2-1"],
        "dram": [["0-0", "0-1"]],
        "worker_l1_size": 1572864,
        "dram_bank_size": 4278190080,
    }
)
A, B = (1, 1), (2, 1)


def packet(i, issue, end, source=A, targets=(B,), size=64):
    return {
        "command_index": i,
        "issue_tick": 100 + issue,
        "end_cycle": end,
        "total_bytes": size,
        "src": [0, *reversed(source)],
        "dst": [[0, y, x] for x, y in targets],
    }


def write(issue, dst=256):
    return Transfer(A, (B,), 0, "WRITE_", 64, 100 + issue, "BRISC", 0, 128, dst)


def cb(tick, what, address, size, point=B):
    return {
        "cb_event": what,
        "timestamp": 100 + tick,
        "cb_index": 5,
        "proc": "TRISC_0",
        "sx": point[0],
        "sy": point[1],
        "address": address,
        "bytes": size,
        "run_host_id": 1,
        "src_device_id": 0,
    }


def test_proportional_area_even_for_small_transfers():
    small = radius_for_bytes(32, CHIP.l1, 10)
    large = radius_for_bytes(2048, CHIP.l1, 10)
    assert small < 0.05
    assert (large / small) ** 2 == pytest.approx(64)
    assert radius_for_bytes(32, CHIP.l1, 10, 64) == large
    assert radius_for_bytes(CHIP.l1, CHIP.l1, 10) == 10
    assert radius_for_bytes(0, CHIP.l1, 10) == 0
    # Physical cores have a 0.16 pitch inset on both sides.
    assert 0.95 < CORE_RADIUS / 0.34 < 1


def test_completion_copy_overwrite_and_reverse_seek():
    group = Traffic(transfers=[write(1), write(2), write(3, 288)])
    rows = [packet(0, 1, 4), packet(1, 2, 5), packet(2, 3, 6)]
    history = Residency(CHIP, rows, group, 100)
    assert history.at(B, 3) is None
    assert history.at(B, 4).resident == history.at(B, 5).resident == 64
    assert history.at(B, 999999).resident == 96
    assert history.at(A, 999999).resident == 64
    assert history.at(B, 4).resident == 64
    assert history.at(B, 0) is None
    assert not history.estimated


def test_cb_publication_consumption_and_late_network_estimate():
    events = [
        cb(1, "reserve", 256, 64),
        cb(4, "push", 256, 64),
        cb(6, "pop", 256, 32),
        cb(12, "pop", 288, 32),
        cb(13, "push", 512, 48),
    ]
    history = Residency(
        CHIP, [packet(0, 2, 10)], Traffic(transfers=[write(2)], buffer_events=events), 100
    )
    assert [history.at(B, t).resident for t in (1, 4, 6, 10, 12, 13)] == [0, 64, 32, 32, 0, 48]
    assert history.at(B, 13).proc == "TRISC_0"
    assert history.at(B, 13).cb == 5
    assert history.at(B, 5).resident == 64


def test_step_scale_uses_largest_visible_core_across_dispatches():
    events = [
        cb(0, "push", 256, 30, point=A),
        cb(1, "push", 256, 48),
        cb(2, "push", 512, 256),
        cb(2, "pop", 512, 256),
        cb(3, "pop", 256, 48),
    ]
    first = Residency(CHIP, [], Traffic(buffer_events=events), 100)
    second = Residency(CHIP, [], Traffic(buffer_events=[cb(1, "push", 256, 65)]), 100)
    step = Step([{"event_id": "a"}, {"event_id": "b"}], {"a": first, "b": second})
    peak = step.peak_bytes(tuple)
    assert peak == 65
    assert step.peak_bytes(int) == 0
    gain = CHIP.l1 / peak
    assert radius_for_bytes(65, CHIP.l1, 10, gain) == pytest.approx(10)
    assert radius_for_bytes(first.at(B, 2).resident, CHIP.l1, 10, gain) ** 2 == pytest.approx(
        100 * 48 / 65
    )
    assert radius_for_bytes(first.at(B, 3).resident, CHIP.l1, 10, gain) == 0


def test_multicast_and_dram_channel_aliases():
    rows = [packet(0, 0, 1, (0, 0), (A, B)), packet(1, 2, 3, A, ((0, 1),))]
    group = Traffic(transfers=[write(0, 128), write(2, 128)])
    history = Residency(CHIP, rows, group, 100)
    assert set(history.levels(1)) == {0, A, B}
    assert all(value.resident == 64 for value in history.levels(3).values())
    unknown = Residency(CHIP, rows, None, 100)
    assert unknown.estimated and unknown.at(B, 10000).resident == 64


def test_capture_read_direction_and_cb_only_dispatch(tmp_path):
    folder = tmp_path / "traces/noc"
    folder.mkdir(parents=True)
    event = {
        "type": "READ",
        "sx": 1,
        "sy": 1,
        "dx": 0,
        "dy": 0,
        "timestamp": 108,
        "src_device_id": 0,
        "run_host_id": 1,
        "proc": "NCRISC",
        "noc": "NOC_0",
        "num_bytes": 128,
        "local_addr": 64,
        "remote_addr": 0x2000000,
        "address_format": "local_remote_v1",
    }
    path = folder / "noc_trace_dev0_ID1.json"
    path.write_text(json.dumps([event, cb(10, "push", 100, 128)]))
    group = read_traffic(tmp_path, CHIP)[0, 1]
    assert len(group.transfers) == len(group.buffer_events) == 1
    read = group.transfers[0]
    assert (read.src_addr, read.dst_addr) == (0x2000000, 64)
    event = {"id": "a", "device": 0, "dispatch_id": 1}
    counts = dict(residency_coverage(tmp_path, [event], CHIP))["a"]
    assert counts["compute_push"] == counts["addressed"] == counts["transfers"] == 1
    group.transfers.clear()
    group.starts[A, "NCRISC"] = 100
    run = SimpleNamespace(
        chip=CHIP,
        path=tmp_path,
        traffic={(0, 1): group},
        events=[{"id": "a", "device": 0, "dispatch_id": 1}],
    )
    row = {"event_id": "a", "recorded_only": "cb", "trace_origin_tick": 100, "end_cycle": 10}
    step = Step.reconstruct(run, [row], lambda: False)
    assert step.count == 11 and not step.missing
    assert step.histories["a"].at(B, 10).resident == 128
    failed = Step.reconstruct(run, [{"event_id": "a", "error": "invalid trace"}], lambda: False)
    assert failed.missing == [0] and not failed.histories


def test_carry_only_proven_live_allocations(tmp_path, monkeypatch):
    folder = tmp_path / "traces/metal"
    folder.mkdir(parents=True)
    events = [{"id": str(i), "device": 0, "dispatch_id": i, "tracy_ns": i * 10} for i in (1, 2, 3)]
    records = [
        {"device": 0, "dispatch_id": i, "mesh": 1, "ranges": [["L1", 256, 48]]} for i in (1, 2, 3)
    ]
    (folder / "residency.jsonl").write_text("\n".join(map(json.dumps, records)))
    pools = {"Device 1 L1": Pool([Allocation(256, 64, 1, 25), Allocation(256, 64, 25, -1)])}
    run = SimpleNamespace(
        events=events,
        pools=pools,
        meta={},
        path=tmp_path,
        chip=CHIP,
        traffic={(0, 1): Traffic(transfers=[write(0)])},
    )
    rows = [
        {"event_id": str(i), "timeline": i, "trace_origin_tick": 100, "end_cycle": 10}
        for i in (1, 2, 3)
    ]
    monkeypatch.setattr(
        "tt_explorer.chip.playback.read_timeline",
        lambda i: {"transfers": [packet(0, 0, 10)] if i == 1 else []},
    )
    step = Step.reconstruct(run, rows, lambda: False)
    assert step.histories["2"].at(B, 0).resident == 48
    assert step.histories["2"].at(A, 0) is None
    assert step.histories["3"].at(B, 0) is None
