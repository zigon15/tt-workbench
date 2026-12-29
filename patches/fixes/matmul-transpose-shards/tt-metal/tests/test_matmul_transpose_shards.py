"""Exact BF16 oracle for the TT-NN 2D multicast left-operand reader.

Host tests need only PyTorch. Run the device cases inside the pinned TT-Metal
pytest tree with TEST_TTNN_TRANSPOSE=1 for a numerical control or
TEST_TTNN_TRANSPOSE=guard for the aligned validation contract.
"""

import os
from typing import NamedTuple

import pytest
import torch

TILE = 32
DEVICE_MODE = os.getenv("TEST_TTNN_TRANSPOSE")


class Case(NamedTuple):
    rows: int
    cols: int
    n: int
    shard_tiles: int
    rhs_l1: bool = False
    sharded_output: bool = True
    full_grid: bool = False


CASES = [
    Case(32, 128, 64, 1, sharded_output=False, full_grid=True),  # Simple Transformer
    Case(64, 128, 64, 2),  # ViT first MLP projection
    Case(64, 64, 128, 2),  # ViT second MLP projection
    Case(64, 64, 64, 2, rhs_l1=True),  # Square projection
    Case(64, 64, 48, 2, rhs_l1=True),  # Partial final output tile
    Case(64, 64, 64, 1, rhs_l1=True),  # Same square matrix on a different input grid
    Case(32, 32, 64, 1, sharded_output=False),  # Single input tile
]


def case_id(case):
    return f"{case.rows}x{case.cols}x{case.n}-shard{case.shard_tiles}"


def operands(rows, cols, n):
    # Each tile starts with a distinct integer; row stripes expose missing
    # transposes inside tiles. One-hot columns eliminate accumulation error.
    row = torch.arange(rows)[:, None]
    col = torch.arange(cols)[None, :]
    tile = (row // TILE) * (cols // TILE) + col // TILE
    dy = (1 + TILE * tile + row % TILE).bfloat16()
    indices = torch.arange(n) % rows
    x = torch.eye(rows, dtype=torch.bfloat16).index_select(1, indices)
    expected = dy.T.index_select(1, indices)
    return dy, x, expected


@pytest.mark.parametrize("case", CASES, ids=case_id)
def test_exact_linear_weight_gradient(case):
    dy, x, expected = operands(case.rows, case.cols, case.n)
    weight = torch.zeros_like(expected, requires_grad=True)
    (gradient,) = torch.autograd.grad(torch.nn.functional.linear(x, weight), weight, dy)
    torch.testing.assert_close(gradient, expected, atol=0, rtol=0)
    assert all(dim % (TILE * case.shard_tiles) == 0 for dim in dy.shape)
    assert dy[::TILE, ::TILE].unique().numel() == dy.numel() // TILE**2
    assert not torch.equal(dy[:TILE, :TILE], dy[:TILE, :TILE].T)


def block_layout(ttnn, shape, shard_tiles):
    height, width = TILE, TILE * shard_tiles
    y, x = shape[0] // height, shape[1] // width
    grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(x - 1, y - 1))})
    return ttnn.MemoryConfig(
        memory_layout=ttnn.TensorMemoryLayout.BLOCK_SHARDED,
        buffer_type=ttnn.BufferType.L1,
        shard_spec=ttnn.ShardSpec(grid, (height, width), ttnn.ShardOrientation.ROW_MAJOR),
    )


@pytest.mark.skipif(
    DEVICE_MODE not in {"1", "guard"}, reason="requires the TT-Metal device fixture"
)
@pytest.mark.parametrize("case", CASES, ids=case_id)
@pytest.mark.parametrize("path", ["interleaved", "explicit", "untransposed", "fused"])
def test_mcast_left_operand(device, case, path):
    import ttnn

    dy, rhs, expected = operands(case.rows, case.cols, case.n)
    lhs = dy.T.contiguous() if path == "explicit" else dy
    fused = path in ("interleaved", "fused")
    if path == "untransposed":
        # Same physical input and shard ownership, without a transpose.
        rhs = torch.eye(case.cols, dtype=dy.dtype)
        expected = dy
    sharded = path != "interleaved"
    a_memory = (
        block_layout(ttnn, lhs.shape, case.shard_tiles) if sharded else ttnn.DRAM_MEMORY_CONFIG
    )
    b_memory = ttnn.L1_MEMORY_CONFIG if case.rhs_l1 else ttnn.DRAM_MEMORY_CONFIG
    a = ttnn.from_torch(lhs, layout=ttnn.TILE_LAYOUT, device=device, memory_config=a_memory)
    b = ttnn.from_torch(rhs, layout=ttnn.TILE_LAYOUT, device=device, memory_config=b_memory)
    assert a.memory_config() == a_memory
    assert b.memory_config() == b_memory
    # Verify upload independently so an input conversion error cannot be
    # mistaken for faulty multicast or a matmul output readback.
    torch.testing.assert_close(
        ttnn.to_torch(ttnn.to_memory_config(a, ttnn.DRAM_MEMORY_CONFIG)), lhs, atol=0, rtol=0
    )
    torch.testing.assert_close(ttnn.to_torch(b), rhs, atol=0, rtol=0)
    output = ttnn.DRAM_MEMORY_CONFIG
    per_core_n = 1
    grid = ((expected.shape[1] + TILE - 1) // TILE, expected.shape[0] // TILE)
    if case.full_grid and path != "untransposed":
        # The automatic program observed in the 32-token dispatch.
        size = device.compute_with_storage_grid_size()
        grid = (size.x, size.y)
        per_core_n = 2
    if case.sharded_output:
        output = ttnn.MemoryConfig(
            memory_layout=ttnn.TensorMemoryLayout.BLOCK_SHARDED,
            buffer_type=ttnn.BufferType.L1,
        )
    program = ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
        compute_with_storage_grid_size=grid,
        in0_block_w=case.shard_tiles,
        out_subblock_h=1,
        out_subblock_w=per_core_n,
        out_block_h=1,
        out_block_w=per_core_n,
        per_core_M=1,
        per_core_N=per_core_n,
        transpose_mcast=False,
        fuse_batch=True,
        fused_activation=None,
    )
    compute = ttnn.init_device_compute_kernel_config(
        device.arch(),
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=True,
        fp32_dest_acc_en=True,
        packer_l1_acc=False,
    )
    options = {
        "transpose_a": fused,
        "program_config": program,
        "memory_config": output,
        "compute_kernel_config": compute,
        "dtype": ttnn.bfloat16,
    }
    if DEVICE_MODE == "guard" and path == "fused" and dy.numel() > TILE**2:
        with pytest.raises(RuntimeError, match="transpose_a with multi-tile sharded input A"):
            ttnn.matmul(a, b, **options)
        return
    result = ttnn.matmul(a, b, **options)
    assert result.memory_config().memory_layout == output.memory_layout
    actual = ttnn.to_torch(ttnn.to_memory_config(result, ttnn.DRAM_MEMORY_CONFIG))
    torch.testing.assert_close(
        actual,
        expected,
        atol=0,
        rtol=0,
        msg=lambda reason: (
            f"{path} tile starts: {actual[::TILE, ::TILE].tolist()}; "
            f"expected {expected[::TILE, ::TILE].tolist()}\n{reason}"
        ),
    )
