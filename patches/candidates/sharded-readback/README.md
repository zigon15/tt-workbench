# Unaligned gradient readback

The [TT-MLIR guard and FileCheck](tt-mlir/01-untilize-readback.patch)
target the reference compiler. In small CNN backward graphs, TT-NN tried
to build a tiled layout from a 32×8 or 32×16 row-major output shard.
For unaligned height-sharded L1 inputs destined for the host, the guard
moves tiled data to interleaved DRAM before `ttnn.to_layout`. No other
candidate is required. The existing tilize workaround is unchanged.

**Validation:** `sharded_readback.mlir` failed at widths 8 and 16 on
the control and passed with the guard. Width 32 passed without an extra
copy on both. [Combined checks](../layout-safety.md#validation) passed
Residual CNN; Tiny CNN and encoder-decoder gradients missed strict limits.
Use the [native backward preset](../../../benchmarks/presets/sharded-readback.json)
with `--no-patches` and then `--candidate sharded-readback`.

**Performance:** The extra device copy uses DRAM. Isolated cost unmeasured.
Retire when the upstream readback handles both widths and the affected
models pass without this change.
