# Aligned scatter ordering

[TT-MLIR 01](../../fixes/tt-mlir/01-scatter/README.md) reorders updates before
flattening scatter windows. The isolated [compiler regression](../../../docs/stack-alignment.md#fix-audit)
passes leading, interleaved and trailing windows. No dependencies.

**Performance:** [Decoder upsampling](../../../docs/optimisations.md#aligned-cnn-layers)
native training at 8×8 took 873,708 median device cycles with an exact
input gradient. The aligned control failed (142.4% relative L2), so the
permutation's incremental cost is unknown.
