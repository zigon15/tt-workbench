# Aligned TT-Metal 05 · BatchNorm mean rounding

**Standard · aligned TT-XLA.** Correct rounding of a Blackhole BF16
training mean when each image contributes one value per channel.

## Problem

At a midpoint the packer rounds away from zero. This changes which BF16
mean gets subtracted before normalisation and can perturb the gradient.

## Solution

Reduce the batch in FP32 and explicitly round ties to even before
centering. The [aligned patch](05-batch-mean.patch) uses the implementation
and regression from [TT-Metal 05](../../../tt-metal/05-batch-mean/README.md)
with shorter include context. It applies after the
[saved variance helper](../01-save-population-variance/README.md).

## Validation

The BF16 singleton
midpoint and FP32 running-variance checks passed in the
[operator audit](../../../../../docs/stack-alignment.md#fix-audit).

On
[ResNet-18 final BatchNorm](../../../../../docs/optimisations.md#aligned-singleton-batchnorm),
outputs and parameter gradients passed on both seeds. Six input-gradient
positions per seed still failed; each was already wrong on the matched
control and none worsened. The 2×2 control stayed exact between builds.
The midpoint, running-variance, aliased-buffer and inference tests passed.

## Performance

One cold 2×32×1×1 two-layer training step took 449,935
device cycles against 472,925 before this fix (−4.86%). Tracked peak
was unchanged. No speed claim for the failing 512-channel layer.

## Upstream status

Retire when upstream passes midpoint, saved-statistics and layer checks
with equivalent or better gradient agreement.
