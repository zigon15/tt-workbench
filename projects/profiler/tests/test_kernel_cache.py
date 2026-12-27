from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest

from profiler.campaign import validate
from profiler.kernel_cache import cache_path, use_cache
from tt_trace.artifacts import WORKSPACE, load


def test_cache_compatibility(tmp_path):
    def path(slot=0, build="abc", campaign="one", **options):
        info = {"build_id": build, "slot": slot, "campaign_id": campaign}
        return cache_path({"provenance": info, "noc": False, **options}, tmp_path)

    assert path() == path(slot=1, campaign="two")
    assert path(kernel_cache="campaign") == path(kernel_cache="campaign", slot=1)
    assert path(kernel_cache="campaign") != path(kernel_cache="campaign", campaign="two")
    assert path(kernel_cache="isolated") != path(kernel_cache="isolated", slot=1)
    assert (
        len(
            {
                path(),
                path(noc=True),
                path(device_timing=True),
                path(build="patched"),
                path(precision="bfloat16"),
                path(noc_firmware={"sha256": "x"}),
                path(op_model={"sha256": "new"}),
                path(profiler_program_support_count=8000),
            }
        )
        == 8
    )


def test_shared_cache_publication_and_recovery(tmp_path):
    root = tmp_path / "cache"
    env = {"TT_METAL_CACHE": str(root)}
    seal = root / "binaries.json"
    group = Barrier(6)

    def worker(i):
        with use_cache({}, env):
            (root / f"{i}.elf").write_bytes(b"binary")
            group.wait(5)
            assert not seal.exists()
            group.wait(5)

    with ThreadPoolExecutor(6) as pool:
        list(pool.map(worker, range(6)))
    assert len(load(seal)) == 6
    with use_cache({}, env):
        assert (root / "1.elf").is_file()
    (root / "1.elf").write_bytes(b"corrupt")
    cfg = {}
    with pytest.raises(KeyboardInterrupt), use_cache(cfg, env):
        assert "kernel_cache_reset" in cfg["compilation"]
        assert not (root / "1.elf").exists()
        with use_cache({}, env):
            (root / "partial.o").touch()
            raise KeyboardInterrupt
    assert not seal.exists()
    with use_cache({}, env):
        assert not (root / "partial.o").exists()
    assert len(list(tmp_path.glob("unverified-*"))) == 2


def test_cache_campaign(tmp_path):
    _, stages = validate(WORKSPACE / "benchmarks/campaigns/jit-cache-validation.json", tmp_path)
    assert stages["cold"]["profiles"] == stages["warm"]["profiles"] == stages["repeat"]["profiles"]
    for count in (1, 3, 6):
        stage = stages[f"full-{count}"]
        assert stage["workers"] == count and len(stage["profiles"]) == 6
        assert stage["profiles"] == stages["full-1"]["profiles"]
        assert all(p["steps"] == 3 and p["noc"] for p in stage["profiles"])
