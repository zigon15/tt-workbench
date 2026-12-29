# Aligned TT-Metal 01 · Saved population variance

**Standard · aligned TT-XLA.** Save the exact type of variance needed
by BatchNorm backward.

## Problem

TT-Metal `cffd1752` applies Bessel's correction when updating running
variance. StableHLO needs the population variance used in forward.
Undoing the correction after a BF16 write would round the value twice.

## Solution

The [helper](01-save-population-variance.patch) saves that value before
rounding. Public `ttnn::batch_norm` keeps the sample variance update.
Requires the matching [TT-MLIR runtime](../../tt-mlir/04-save-population-variance/README.md).

## Validation

[Public API regressions](../../../../../docs/optimisations.md#aligned-batchnorm)
covered training, inference and aliasing. The two-layer diagnostic passed
20/20 checks with the matching runtime and private statistics buffers.

## Performance

[ResNet-18 BatchNorm, 8×8 training](../../../../../docs/optimisations.md#aligned-cnn-layers):
277,824 → 274,827 median cycles (−1.08%) with the compiler changes.
**Independent cost unmeasured · low risk.** The helper reuses the existing
unit-momentum write and skips the sample correction on the saved path.

## Upstream status

Retire together when upstream exposes the required saved
statistics and passes the same tests.
