# Aligned convolution reduction blocks

[TT-Metal 02](../../fixes/tt-metal/02-conv-blocks/README.md) counts
reduction blocks independently of the output shard count. The asymmetric
test passes with [reader sizing](../aligned-conv-reader/README.md) first;
the original reader aborted before exposing the error. Apply before
[partial reloads](../aligned-conv-partials/README.md).

The [4×4 projection and 8×8 block](../../../docs/optimisations.md#aligned-convolution-isolation)
preserved every compared tensor. Both used disabled L1 packing; only the
[operator audit](../../../docs/stack-alignment.md#fix-audit) exercised the
affected packing decision.

**Performance:** [Native 4×4 projection](../../../docs/optimisations.md#recovered-projection-timing)
matched reader sizing alone at 2,101,372.5 median device cycles with
unchanged tracked peak memory and dispatch counts. Packing was off.
