# Channels-last inference

**Opt-in · reference TT-XLA.** Keep compatible operations in a shared layout between inference convolutions.

## Problem

The model represents images as `[N,C,H,W]` while the convolution consumes channels last, `[N,H,W,C]`. Returning to channels first after every convolution can force two full tensor permutations around a simple ReLU.

## Solution

[TT-XLA](tt-xla/01-channels-last.patch) flattens channels-last rows for inference normalisation, ReLU and residual additions so inverse permutations can cancel. Host input packing is a [separate option](../../../docs/optimisations.md#workbench-overrides).

The rewrite views each pixel as one row of `C` values, applies fixed per-channel BatchNorm scale and shift or a pointwise operation, then restores the model shape. Residual inputs must have equal shapes.

## Performance

The [six-set Full run](../../../docs/optimisations.md#full-tt-xla-inference-baseline) reduced ResNet-18 64×64 inference permutations from 37 to one and reshapes from 37 to two. Median level 2 cycles fell from 1,299,104 to 357,556 across all six changes.

**Isolated cost unmeasured · moderate risk.** If the compiler cannot cancel inverse permutations, extra conversions may increase traffic.

## Validation

[CPU regressions](../../../tests/test_resnet_performance.py) check eager equivalence with and without bias and reuse of updated statistics.
