# Aligned TT-Metal 03 · Projection gradient regression

**Standard regression · aligned TT-XLA.** Isolate the interaction between
asymmetric channel sharding and L1 accumulation.

## Problem

The normal projection control runs with packing off. It can return correct
values even when enabling packing would select the wrong partial format.
The original reader also aborted before exposing the error.

## Solution

[TT-Metal 02](../../../tt-metal/02-conv-blocks/README.md) counts
reduction blocks independently of the output shard count. The asymmetric
test passes with standard [reader sizing](../../../tt-metal/01-conv-reader/README.md);
the [projection regression](03-test-projection-gradient.patch) explicitly
tests each channel configuration with packing on and off.

## Validation

The [4×4 projection and 8×8 block](../../../../../docs/optimisations.md#aligned-convolution-isolation)
preserved every compared tensor with packing off. Both channel configurations
failed only on the reader-only build with packing enabled. Adding 02
passed all four [forward and gradient checks](../../../../../docs/optimisations.md#packed-projection-gradients).
For the control apply only the new test file. For the candidate apply
the pinned fix first.

## Performance

**Negligible risk.** This patch only adds tests. With 02, [native 4×4 projection](../../../../../docs/optimisations.md#recovered-projection-timing)
matched reader sizing alone at 2,101,372.5 median device cycles with
unchanged tracked peak memory and dispatch counts. Packing-on cost is unmeasured.

## Upstream status

Retire when the unmodified factory passes both packing modes and the asymmetric operator test.
