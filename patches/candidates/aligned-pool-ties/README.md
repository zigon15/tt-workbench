# Aligned max-pool ties

[TT-Metal 04](../../fixes/tt-metal/04-pool-ties/README.md) preserves the first
maximum for Blackhole row-major pooling with indices. The [three regressions](../../../docs/stack-alignment.md#fix-audit)
pass for values and indices with this fix alone. No dependencies.

**Performance:** Unmeasured. Only indexed pooling exercises the fix.
