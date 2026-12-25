from tt_memory import Allocation, Pool, tensor_rows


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
