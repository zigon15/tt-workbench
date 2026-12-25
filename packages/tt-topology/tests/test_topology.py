from tt_topology import Link, Topology, payload_route


def test_worker_endpoints_are_shared_by_dram_channel():
    chip = Topology(
        {
            "arch_name": "BLACKHOLE",
            "grid": {"x_size": 3, "y_size": 2},
            "dram": [["0-0", "0-1"]],
            "dram_views": [{"channel": 0, "worker_endpoint": [1, 0]}],
            "functional_workers": ["1-1", "2-1"],
        }
    )
    assert chip.endpoints[0, 0] == (0, 1)
    assert chip.endpoints[0, 1] == (0, 0)
    assert chip.bank[0, 0] == chip.bank[0, 1]
    assert chip.tiles[2, 1] == "Tensix"


def test_multicast_shares_one_prefix():
    links = payload_route(3, 2, 0, (0, 1), ((1, 1), (2, 1)))
    assert links == (Link(0, (0, 1), (1, 1)), Link(0, (1, 1), (2, 1)))
