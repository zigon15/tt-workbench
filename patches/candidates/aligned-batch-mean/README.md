# Aligned BatchNorm mean rounding

The [aligned patch](tt-metal/05-batch-mean.patch) uses the implementation
and regression from [TT-Metal 05](../../fixes/tt-metal/05-batch-mean/README.md)
with shorter include context. It applies after the
[aligned standard series](../../fixes/aligned/README.md). The BF16 singleton
midpoint and FP32 running-variance checks passed in the
[operator audit](../../../docs/stack-alignment.md#fix-audit).

**Recommendation: promote for Blackhole BF16 singleton means.** On
[ResNet-18 final BatchNorm](../../../docs/optimisations.md#aligned-singleton-batchnorm),
outputs and parameter gradients passed on both seeds. Six input-gradient
positions per seed still failed; each was already wrong on the matched
control and none worsened. The 2×2 control stayed exact between builds.
The midpoint, running-variance, aliased-buffer and inference tests passed.
Retire when upstream passes midpoint, saved-statistics and layer checks
with equivalent or better gradient agreement.

**Performance:** One cold 2×32×1×1 two-layer training step took 449,935
device cycles against 472,925 on aligned standard (−4.86%). Tracked peak
was unchanged. No speed claim for the failing 512-channel layer.
