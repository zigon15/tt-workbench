# TT-MLIR 03 · BatchNorm buffer isolation

Equal-width layers can share initial statistics after common subexpression
elimination. TT-NN writes them in place, so one layer could overwrite
another layer's backward state. The [TTIR to TTNN conversion](03-batch-norm.patch)
gives each shared writable statistic a distinct copy. Single-use buffers
stay unchanged. Related: [TT-MLIR #8561](https://github.com/tenstorrent/tt-mlir/issues/8561).

**Regression:** `Dialect/TTIR/batch_norm/batch_norm_training_test.mlir`
checks shared initial values. The [aligned diagnostic](../../../../docs/optimisations.md#aligned-batchnorm)
passed 20/20 checks with this fix and a separate variance correction.
Retire when upstream preserves distinct saved statistics through backward.

**Performance:** The copy cost is unmeasured. The combined diagnostic was untimed.
