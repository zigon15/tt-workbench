# Aligned convolution reader sizing

[TT-Metal 01](../../fixes/tt-metal/01-conv-reader/README.md) budgets headers
and segment pairs for narrow outputs. Both isolated Blackhole regressions
pass on the [aligned pins](../../../docs/stack-alignment.md#fix-audit).
No dependencies. Wider bounds can affect L1 and shard selection.

**Performance:** [ResNet-18 projection](../../../docs/optimisations.md#aligned-cnn-layers)
native training at 2×2 matched the aligned control exactly: 2,022,332.5
median device cycles and identical tensors. This unaffected layer does
not measure recovery cost. The [4×4 projection](../../../docs/optimisations.md#aligned-convolution-isolation)
reproduced the full model's 264-byte page overflow and passed with this
fix alone at [2,101,372.5 median device cycles](../../../docs/optimisations.md#recovered-projection-timing).
The control has no backward tensors or valid timing.
