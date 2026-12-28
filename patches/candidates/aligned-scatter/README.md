# Aligned scatter ordering

[TT-MLIR 01](../../fixes/tt-mlir/01-scatter/README.md) reorders updates before
flattening scatter windows. The isolated [compiler regression](../../../docs/stack-alignment.md#fix-audit)
passes leading, interleaved and trailing windows. No dependencies.

**Performance:** Unmeasured. Additional permutations can cost dispatches.
