# TT-MLIR 01 · Scatter update ordering

StableHLO scatter expands indices one window at a time. Flattening updates
in input order can send upsampling gradients to the wrong locations.
The [TTIR lowering](01-scatter.patch) puts scatter dimensions before
window dimensions when needed. Related: [TT-MLIR #8570](https://github.com/tenstorrent/tt-mlir/issues/8570).

**Regression:** `Conversion/StableHLOToTTIR/scatter_op.mlir` covers leading,
interleaved and trailing windows. The [unpatched aligned compiler](../../../../docs/stack-alignment.md#fix-audit)
missed the first two permutations. Retire when upstream preserves update
order for all three cases and passes the affected upsampling gradients.

**Performance:** Unmeasured. Reordered inputs can require a permutation.
