# Aligned BatchNorm mean rounding

The [aligned patch](tt-metal/05-batch-mean.patch) uses the implementation
and regression from [TT-Metal 05](../../fixes/tt-metal/05-batch-mean/README.md)
with shorter include context. It applies alone or after
[aligned-batchnorm](../aligned-batchnorm/README.md). The BF16 singleton
midpoint and FP32 running-variance checks passed in the
[operator audit](../../../docs/stack-alignment.md#fix-audit).

**Performance:** Unmeasured. The FP32 reduction and casts only affect
Blackhole BF16 training at spatial size 1×1.
