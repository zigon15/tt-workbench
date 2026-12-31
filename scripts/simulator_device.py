"""Pytest fixture for direct TT-NN checks without upstream hardware discovery."""

import os

import pytest


@pytest.fixture(scope="module")
def device():
    if os.environ.get("TT_METAL_SIMULATOR") != "/stack/toolchains/ttsim/blackhole/libttsim.so":
        pytest.fail("Missing private Blackhole simulator")
    import ttnn

    handle = ttnn.open_device(device_id=0)
    try:
        yield handle
    finally:
        ttnn.close_device(handle)
