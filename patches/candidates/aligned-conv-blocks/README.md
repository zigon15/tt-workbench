# Aligned convolution reduction blocks

[TT-Metal 02](../../fixes/tt-metal/02-conv-blocks/README.md) counts
reduction blocks independently of the output shard count. The asymmetric
test passes with standard [reader sizing](../../fixes/tt-metal/01-conv-reader/README.md);
the original reader aborted before exposing the error. No optional dependencies.

The [4×4 projection and 8×8 block](../../../docs/optimisations.md#aligned-convolution-isolation)
preserved every compared tensor with packing off. The direct
[projection regression](tt-metal/03-test-projection-gradient.patch)
enables and disables packing explicitly. Both channel configurations
failed only on the standard build with packing enabled. The candidate
passed all four [forward and gradient checks](../../../docs/optimisations.md#packed-projection-gradients).
For the control apply only the new test file. For the candidate apply
the pinned fix first. Retire when the unmodified factory passes both
packing modes and the asymmetric operator test.

**Performance:** [Native 4×4 projection](../../../docs/optimisations.md#recovered-projection-timing)
matched reader sizing alone at 2,101,372.5 median device cycles with
unchanged tracked peak memory and dispatch counts. Packing-on cost is unmeasured.
