# Aligned max-pool ties

[TT-Metal 04](../../fixes/tt-metal/04-pool-ties/README.md) preserves the first
maximum for Blackhole row-major pooling with indices. The [three regressions](../../../docs/stack-alignment.md#fix-audit)
pass for values and indices with this fix alone. No dependencies.

**Performance:** [ResNet-18 max pooling](../../../docs/optimisations.md#aligned-cnn-layers)
native training at 16×16 took 133,265.5 median device cycles. The input
gradient passed after the aligned control failed. No valid speed comparison.
Only indexed pooling exercises the fix.
