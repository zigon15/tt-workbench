# Aligned BatchNorm buffer isolation

This standalone [TT-MLIR 03](../../fixes/tt-mlir/03-batch-norm/README.md)
keeps shared initial statistics from aliasing writable outputs. The aligned
lowering regression passed. No dependencies. [aligned-batchnorm](../aligned-batchnorm/README.md)
already includes this fix and also addresses the variance correction.

**Performance:** Isolated cost unmeasured. See the
[combined diagnostic](../../../docs/optimisations.md#aligned-batchnorm).
