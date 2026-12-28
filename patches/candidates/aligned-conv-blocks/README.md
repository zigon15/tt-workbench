# Aligned convolution reduction blocks

[TT-Metal 02](../../fixes/tt-metal/02-conv-blocks/README.md) counts
reduction blocks independently of the output shard count. The asymmetric
test passes with [reader sizing](../aligned-conv-reader/README.md) first;
the original reader aborted before exposing the error. Apply before
[partial reloads](../aligned-conv-partials/README.md).

**Performance:** Unmeasured. See the [operator audit](../../../docs/stack-alignment.md#fix-audit).
