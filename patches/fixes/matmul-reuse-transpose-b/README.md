# Transposed right operand in sharded reuse matmul

**Standard · TT-NN · aligned TT-XLA and TT-Crank.** Protect `A @ Bᵀ` when the reuse program consumes sharded B.

## Problem

`reader_writer_bmm_tile_layout_in1.cpp` skips B's transpose strides in `IN1_SHARDED` mode. A complete 64×64 matrix fits on one core, but the off-diagonal tiles still need to exchange places. Shape checks alone accept the square matrix.

## Solution

The [reuse validator](tt-metal/01-check-reuse-transpose-b.patch) rejects sharded `transpose_b` when both matrix axes span multiple tiles. The check uses B's padded shape and actual tile dimensions. One-tile axes, interleaved B and ordinary products retain the existing validation. No other guard is required.

## Validation

`test_reuse_transpose_b.py` multiplies by identity in one or two batches, checking exact input readback, interleaving and explicit transposition. The two-batch 64×64 control returned 4,096 wrong values out of 8,192. All eight cases passed on the [combined build](../../../docs/operator-results.md#sharded-matmul-readers).

## Performance

**Untimed · moderate risk.** An alternative layout can require a copy of B and increase L1 or DRAM traffic.

## Limitations

Exposure was established at operator level. Direct callers must interleave B or transpose it explicitly before requesting reuse.

## Upstream status

Remove when upstream rejects unsafe layouts or reorders B correctly and passes the single- and multi-batch regressions.
