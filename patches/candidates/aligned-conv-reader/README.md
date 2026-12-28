# Aligned convolution reader sizing

[TT-Metal 01](../../fixes/tt-metal/01-conv-reader/README.md) budgets headers
and segment pairs for narrow outputs. Both isolated Blackhole regressions
pass on the [aligned pins](../../../docs/stack-alignment.md#fix-audit).
No dependencies. Wider bounds can affect L1 and shard selection.

**Performance:** [ResNet-18 projection](../../../docs/optimisations.md#aligned-cnn-layers)
native training at 2×2 matched the aligned control exactly: 2,022,332.5
median device cycles and identical tensors. This unaffected layer does
not measure recovery cost. The original full ResNet-18 control aborted.
