# Transposed left operand in sharded reuse matmul

**Standard · TT-NN · aligned TT-XLA and TT-Crank.** Protect batched products such as the attention value gradient `Pᵀ @ dContext`.

## Problem

`reader_bmm_tile_layout_in0.cpp` publishes the local shard directly when `IN0_SHARDED` is set. For a 64×64 matrix with 32×64 shards, the first core owns tiles (0,0) and (0,1). A transpose needs (0,0) and (1,0). Transposing inside each tile cannot recover the missing second tile. Even a single shard containing both rows needs a different read order.

## Solution

The [reuse validator](tt-metal/01-check-reuse-transpose-a.patch) rejects `transpose_a` on a sharded matrix with multiple tile rows and columns. It checks each matrix before batch fusion. Interleaved inputs, explicit transposes, one-tile axes and untransposed inputs retain existing checks. Independent of the [multicast guard](../matmul-transpose-shards/README.md).

## Validation

`test_reuse_transpose_a.py` checks two heads, single- and multi-core matrices, exact BF16 input readback and both legal alternatives. The 64×64 split control returned 2,048 wrong values out of 4,096. All eight cases passed on the combined build. ViT recovered all six gradients in the [operator and model checks](../../../docs/operator-results.md#sharded-matmul-readers).

## Performance

**Untimed · moderate risk.** Interleaving may add a reshard or DRAM traffic. ViT replaced two shard conversions with explicit transposes at unchanged dispatch count and tracked peak memory.

## Limitations

Direct callers must interleave A or transpose it explicitly. This guard does not implement cross-core tile reads.

## Upstream status

Remove when upstream rejects unsafe layouts or addresses transposed tiles correctly and passes the split, local and ViT gradient checks.
