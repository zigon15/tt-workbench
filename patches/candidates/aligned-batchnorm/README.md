# Aligned TT-XLA BatchNorm

`--candidate aligned-batchnorm` targets TT-MLIR `7dfb8586` and TT-Metal
`cffd1752`. Use the [one-step preset](../../../benchmarks/presets/alignment-batchnorm.json)
with the standard wheel workaround and no precision patches.

- The pinned [TT-MLIR 03](../../fixes/tt-mlir/03-batch-norm/README.md) keeps
  each layer's writable buffers distinct. Omit `aligned-bn-buffers` when
  selecting this set. Apply `aligned-batch-mean` afterwards if needed.
- TT-Metal exposes the population variance before the running-statistics
  correction. Public `ttnn::batch_norm` retains its sample variance update.
- [TT-MLIR 04](tt-mlir/04-save-population-variance.patch) marks StableHLO
  training results through TTIR reshaping, TTNN conversion and FlatBuffer
  serialization. Only marked calls use the helper. The TT-XLA wheel adapter
  corrects running variance once. Inference and ordinary TTNN updates,
  including momentum 1, retain their existing paths.

Rebuild compiler and runtime together. The appended `save_batch_stats` field
defaults to false. Recompile old graphs; use their pinned builds for replay.
Scope is aligned TT-XLA's FlatBuffer runtime. The StableHLO regression
checks absolute error because
correlation cannot distinguish variance from twice that variance.
See the [fix guide](../../fixes/README.md#batchnorm-and-upgrades).

**Performance:** [Isolated ResNet-18 BatchNorm](../../../docs/optimisations.md#aligned-cnn-layers)
native training at 8×8 used 274,827 median device cycles against 277,824
on the aligned control (−1.08%). This excludes shared-buffer copies.

The untimed [two-layer diagnostic](../../../docs/stack-alignment.md#matched-validation)
improved from 7/20 to 20/20 checks. All four parameter gradients matched
exactly. The standard build reproduced double correction and shared buffers.
The shared-buffer lowering
test and the marked StableHLO and unmarked unit-momentum cases passed
`ttmlir-opt` and `FileCheck`. With the original candidate, the StableHLO
variance regression went from maximum error 4.0 (limit 0.01) to passing.
See [matched results](../../../docs/optimisations.md#aligned-batchnorm).
In the [8×8 block](../../../docs/optimisations.md#aligned-resnet-18-block),
this set alone preserved the control's ReLU inputs, outputs and masks.
All seven gradients still failed strict CPU checks.
Retire the fixes when upstream preserves distinct saved tensors and population
variance through backward, with one correction in running updates. Verify
both the diagnostic and affected training workloads.
