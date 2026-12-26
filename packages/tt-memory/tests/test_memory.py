from tt_memory import Allocation, Pool, read_pools, tensor_rows


def test_optional_core_locations(tmp_path):
    path = tmp_path / "allocations.csv"
    path.write_text(
        "pool,address,bytes,alloc_ns,free_ns,device,core_x,core_y\n"
        "Device 1 L1,12,128,20,30,1,0,1\n"
        "Device 0 L1,12,64,20,30,0,0,1\n"
        "Device 0 L1,32,16,20,30,,,\n"
    )
    pools, cores = read_pools(path, [1])
    assert list(pools) == ["Device 0 L1"] and pools["Device 0 L1"].live(20) == 80
    assert list(cores) == [(0, (0, 1))]
    assert cores[0, (0, 1)].live(20) == 64
    assert cores[0, (0, 1)].live(None) is None


def test_reused_address_and_open_allocation():
    records = [Allocation(16, 32, 4, 7), Allocation(16, 64, 7, -1)]
    pool = Pool(records)
    assert pool.live(3) == 0
    assert pool.live(6) == 32
    assert pool.active(7) == [records[1]]
    assert pool.live(8) == pool.peak == 64


def test_logical_and_padded_footprints():
    shape = {"W": "1[1]", "Z": "32[32]", "Y": "32[8]", "X": "32[8]"}
    (tensor,) = tensor_rows("feature", {"shape": shape, "dtype": "BFLOAT16"})
    assert tensor.size() == 4096
    assert tensor.size(padded=True) == 65536
