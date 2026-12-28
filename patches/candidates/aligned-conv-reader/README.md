# Aligned convolution reader sizing

[TT-Metal 01](../../fixes/tt-metal/01-conv-reader/README.md) budgets headers
and segment pairs for narrow outputs. Both isolated Blackhole regressions
pass on the [aligned pins](../../../docs/stack-alignment.md#fix-audit).
No dependencies. Wider bounds can affect L1 and shard selection.

**Performance:** Unmeasured. The original ResNet-18 control aborted.
