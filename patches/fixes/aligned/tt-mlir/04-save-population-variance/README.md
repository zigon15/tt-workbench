# Aligned TT-MLIR 04 · Saved BatchNorm statistics

On `7dfb8586`, StableHLO expects population statistics in both saved buffers.
The [lowering and runtime fix](04-save-population-variance.patch) carries
`save_batch_stats` through reshaping, TTNN conversion and FlatBuffer
serialization. Unmarked training graphs, including momentum 1, retain
ordinary running updates. Rebuild compiler and runtime together and
recompile graphs. Scope is the aligned TT-XLA FlatBuffer runtime.

Apply after [03](../../../tt-mlir/03-batch-norm/README.md) with
[Metal 01](../../tt-metal/01-save-population-variance/README.md) and the
[wheel correction](../../../tt-xla/01-batch-norm-wheel/README.md).
The patch tests marked StableHLO, unmarked unit momentum and absolute
variance error. The [two-layer diagnostic](../../../../../docs/optimisations.md#aligned-batchnorm)
went from 7/20 to 20/20 strict checks. Retire when upstream preserves saved
statistics and applies one correction to running variance.

**Performance:** With Metal 01 and private buffers, isolated 8×8 ResNet-18
BatchNorm training took [274,827 vs 277,824 median cycles](../../../../../docs/optimisations.md#aligned-cnn-layers)
on the aligned control. Shared copies are untimed. The
[block](../../../../../docs/optimisations.md#aligned-resnet-18-block) still
fails strict gradients.
