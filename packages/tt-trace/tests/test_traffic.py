from types import SimpleNamespace

from tt_topology import Link
from tt_trace.noc import Traffic, Transfer
from tt_trace.traffic import measure


def test_link_sharing_is_per_flow_and_fabric():
    chip = SimpleNamespace(width=3, height=2, tiles={})

    def send(source, *targets, network=0):
        return Transfer(source, targets, network, "WRITE_", 32, 10, "BRISC", 0)

    broadcast = send((0, 0), (1, 1), (2, 1))
    first = Link(0, (0, 0), (1, 0))
    repeated = measure(chip, Traffic(), [broadcast, broadcast])
    assert repeated.links[first]["bytes"] == 64 and not repeated.links[first]["shared"]
    assert repeated.flows[0].commands == [broadcast, broadcast]
    crossing = send((1, 0), (1, 1))
    horizontal = send((0, 0), (2, 0))
    opposite = send((1, 0), (0, 0), network=1)
    disjoint = measure(chip, Traffic(), [horizontal, crossing, opposite])
    assert not any(u["shared"] for u in disjoint.links.values())
    loads = measure(chip, Traffic(), [broadcast, horizontal, opposite]).links
    assert loads[first]["shared"] and loads[first]["flows"] == 2
    assert loads[Link(1, (1, 0), (0, 0))]["commands"] == 1
