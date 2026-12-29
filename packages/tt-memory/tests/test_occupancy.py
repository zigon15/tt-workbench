import json
from types import SimpleNamespace

from tt_memory import read_locations
from tt_memory.occupancy import Occupancy, Usage

CHIP = SimpleNamespace(
    tiles={(1, 1): "Tensix", (2, 1): "Tensix", (0, 0): "DRAM", (0, 1): "DRAM"},
    channels=[[(0, 0), (0, 1)]],
    bank={(0, 0): 0, (0, 1): 0},
    l1=1000,
    dram=2000,
)
EVENT = {"id": "a", "device": 0, "dispatch_id": 7}
SAMPLE = {
    "version": 1,
    "device": 0,
    "mesh": 1,
    "dispatch_id": 7,
    "l1": [[1, 1, 440, 60, 0], [2, 1, 0, 0, 0]],
    "dram": [[0, 1, 1700]],
}


def test_snapshot_identity_capacity_and_components(tmp_path):
    path = tmp_path / "memory.jsonl"
    rows = [dict(SAMPLE, mesh=9), SAMPLE, dict(SAMPLE, dispatch_id=8, l1=[[2, 1, 411, 0, 600]])]
    path.write_text("\n".join(map(json.dumps, rows)))
    index = Occupancy(path, CHIP, [9])
    sample = index.sample(EVENT)
    assert sample.mesh == 1 and sample.fullest == (50, 85)
    assert sample.at(CHIP, (0, 1)) is sample.at(CHIP, (0, 0))
    exported = list(sample.export(EVENT, CHIP))
    assert len(exported) == 3
    assert exported[0]["tracked_bytes"] == 500 and exported[0]["circular_bytes"] == 60
    assert exported[1]["tracked_bytes"] == 0
    assert exported[2]["channel"] == 0 and exported[2]["occupancy_pct"] == 85
    assert not index.sample(dict(EVENT, device=1)).located
    assert not index.sample(dict(EVENT, dispatch_id=9)).located
    other = index.sample(dict(EVENT, dispatch_id=8))
    assert other.cores[2, 1].percent == 101.1 and other.at(CHIP, (1, 1)) is None
    assert Usage(1, None).percent is None and Usage(0, 0).percent is None


def test_bad_samples_are_unavailable_without_losing_valid_calls(tmp_path):
    path = tmp_path / "memory.jsonl"
    rows = [
        SAMPLE,
        SAMPLE,
        dict(SAMPLE, dispatch_id=8, dram=[[0, 0, 12], [0, 1, 12]]),
        dict(SAMPLE, dispatch_id=9, l1=[[1, 1, -1, 0, 0]]),
        dict(SAMPLE, dispatch_id=10),
    ]
    path.write_text("\n".join(map(json.dumps, rows)) + '\n{"version":')
    index = Occupancy(path, CHIP)
    assert index.rejected == 4
    for dispatch in (7, 8, 9):
        sample = index.sample(dict(EVENT, dispatch_id=dispatch))
        assert not sample.located and sample.warning
    assert index.sample(dict(EVENT, dispatch_id=10)).located


def test_explicit_placements_and_legacy_aggregate_fallback(tmp_path):
    path = tmp_path / "allocations.csv"
    path.write_text(
        "pool,address,bytes,alloc_ns,free_ns,device,core_x,core_y,channel\n"
        "Device 0 L1,100,225,1,5,0,1,1,\n"
        "Device 0 L1,100,400,5,-1,0,1,1,\n"
        "Device 0 DRAM,33,512,1,5,0,,,0\n"
        "Device 0 DRAM,34,128,1,-1,,,,\n"
    )
    pools, cores, channels = read_locations(path)
    index = Occupancy(tmp_path / "absent", CHIP, cores=cores, channels=channels)
    assert not index.sample(EVENT).located
    a = index.sample(dict(EVENT, tracy_ns=1))
    b = index.sample(dict(EVENT, tracy_ns=5))
    assert a.cores[1, 1].used == 225 and b.cores[1, 1].used == 400
    assert a.channels[0].used == 512 and b.channels[0].used == 0
    assert pools["Device 0 DRAM"].live(5) == 128
    assert a.cores[1, 1].circular is None and a.at(CHIP, (2, 1)) is None
