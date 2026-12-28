# Unaligned gradient readback

The [TT-MLIR guard and FileCheck](tt-mlir/01-untilize-readback.patch)
target the reference compiler. In small CNN backward graphs, TT-NN tried
to build a tiled layout from a 32×8 or 32×16 row-major output shard.
For unaligned height-sharded L1 inputs destined for the host, the guard
moves tiled data to interleaved DRAM before `ttnn.to_layout`. No other
candidate is required. The existing tilize workaround is unchanged.

**Validation:** On TT-MLIR `3ef204e5`, `sharded_readback.mlir` failed at
widths 8 and 16 on the control. With only this guard, all five
`DecomposeLayouts` files passed FileCheck using the default descriptor.
The width 32 IR was byte-identical, with no extra copy.
[Matrix checks](tt-mlir/02-test-matrix-reads.patch) cover 96×47 on three
cores, an aligned 96×64 matrix and an interleaved 96×47 control.
[This guard alone](../../../docs/optimisations.md#isolated-layout-guards)
recovered Residual CNN backward. [Isolated ReLU probes](../../../docs/optimisations.md#layout-guards-and-gradient-mismatches)
showed that Tiny CNN and encoder-decoder now complete level 2 backward.
All 24 tensors matched standard level 1 exactly, including its CPU mismatches.
Use the [native backward preset](../../../benchmarks/presets/sharded-readback.json)
with `--no-patches` and then `--candidate sharded-readback`.

**Performance:** The extra device copy uses DRAM. Isolated cost unmeasured.
Retire when the upstream readback handles both widths and the affected
models pass without this change.
