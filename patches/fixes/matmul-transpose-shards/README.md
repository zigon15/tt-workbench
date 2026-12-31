# Transposed matmul shard ownership

**Standard · TT-NN · aligned TT-XLA and TT-Crank.** Protect weight gradients computed as `dYᵀ @ X`.

## Problem

The 2D block-sharded and 1D width-sharded multicast programs share a reader that selects a sender by reduction block and reads local tiles in storage order. Even on one core, transposing each tile of a 64×64 matrix leaves the two off-diagonal tiles in the wrong places. A 32×128 matrix spread across four core columns needs four tile rows after transposition. The reader still searches each row for its original sender, which may lie outside the input grid. See the [saved trace](../../../docs/operator-results.md#level-2-transformer-gradients).

## Solution

The [TT-NN validator](tt-metal/01-validate-transposed-a.patch) rejects `transpose_a` on multi-tile sharded A in both multicast programs, including height-sharded readers that also consume local rows in storage order. The compiler can then choose a legal layout. One-tile matrices, untransposed operands and interleaved A keep the existing path. No other set is required.

## Validation

The patch includes `test_block_sharded_transpose_a.py` for one tile, a row, a column and a square, including 1D multicast on a single shard. It checks rejection and exact interleaved results. All 12 Blackhole TT-Sim cases passed. The [tile oracle](tt-metal/tests/test_matmul_transpose_shards.py) also covers explicit transposes and partial outputs. See [combined layer results](../../../docs/operator-results.md#transpose-layout-checks).

## Performance

**Timing unmeasured · moderate risk.** A legal replacement can require an extra reshard or DRAM transfer, reducing parallelism or increasing traffic.

## Limitations

Direct callers specifying an unsupported program must interleave A or transpose it explicitly. The guard is conservative: it excludes even multi-tile cases where a particular shard assignment might be safe. The XLA layers exercise block and width sharding; height sharding was checked at operator level only.

## Upstream status

Remove when upstream rejects these layouts or reads the correct transposed tiles, and the operator controls and both MLP gradient checks pass.
