"""Direct callers of the two TT-NN scatter writers on Blackhole TT-Sim."""

import os

import pytest
import torch


@pytest.fixture(scope="module")
def device():
    if os.environ.get("TT_CRANK_USE_SIMULATOR") != "1" or not os.environ.get("TT_METAL_SIMULATOR"):
        pytest.skip("requires the pinned Blackhole simulator runtime")
    import ttnn

    handle = ttnn.open_device(device_id=0)
    try:
        yield handle
    finally:
        ttnn.close_device(handle)


@pytest.mark.parametrize(
    "dtype,reduce", [(torch.float32, "add"), (torch.bfloat16, "add"), (torch.float32, None)]
)
@pytest.mark.parametrize("layout", ["interleaved", "height", "block", "width", "single"])
def test_row_boundaries(device, dtype, reduce, layout):
    import ttnn

    width = 64
    memory = ttnn.DRAM_MEMORY_CONFIG
    if layout != "interleaved":
        kind, columns, rows = {
            "block": (ttnn.TensorMemoryLayout.BLOCK_SHARDED, 2, 2),
            "width": (ttnn.TensorMemoryLayout.WIDTH_SHARDED, 2, 1),
            "height": (ttnn.TensorMemoryLayout.HEIGHT_SHARDED, 1, 2),
            "single": (ttnn.TensorMemoryLayout.BLOCK_SHARDED, 1, 1),
        }[layout]
        grid = ttnn.CoreRangeSet(
            {ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(columns - 1, rows - 1))}
        )
        shard = ttnn.ShardSpec(
            grid, (32 // rows, width // columns), ttnn.ShardOrientation.ROW_MAJOR
        )
        memory = ttnn.MemoryConfig(kind, ttnn.BufferType.L1, shard)

    base = torch.zeros(32, width, dtype=dtype)
    # Reverse the columns and use distinct row values to expose page aliasing.
    index = torch.arange(width - 1, -1, -1).repeat(32, 2 if reduce else 1)
    source = (torch.arange(index.numel()) % 97).view_as(index).to(dtype)
    expected = base.scatter_add(1, index, source) if reduce else base.scatter(1, index, source)

    def upload(t):
        return ttnn.from_torch(t, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)

    inputs = upload(base), 1, upload(index.int()), upload(source)
    if layout in ("block", "width"):
        with pytest.raises(RuntimeError, match="Scatter requires each output row"):
            ttnn.scatter(*inputs, memory_config=memory, reduce=reduce)
        return
    output = ttnn.scatter(*inputs, memory_config=memory, reduce=reduce)
    output = ttnn.to_memory_config(output, ttnn.DRAM_MEMORY_CONFIG)
    torch.testing.assert_close(ttnn.to_torch(output), expected, rtol=0, atol=0)
