# Aligned BatchNorm mean rounding

The [aligned patch](tt-metal/05-batch-mean.patch) uses the implementation
and regression from [TT-Metal 05](../../fixes/tt-metal/05-batch-mean/README.md)
with shorter include context. It applies after the
[aligned standard series](../../fixes/aligned/README.md). The BF16 singleton
midpoint and FP32 running-variance checks passed in the
[operator audit](../../../docs/stack-alignment.md#fix-audit).

**Performance:** Untimed. On [ResNet-18 final BatchNorm](../../../docs/optimisations.md#aligned-singleton-batchnorm)
the output and parameter gradients passed after rounding changed. Input
gradient error fell from 49.59% to 0.374% relative L2, but strict checks
still failed. The FP32 reduction and casts only affect Blackhole BF16
training at spatial size 1×1.
