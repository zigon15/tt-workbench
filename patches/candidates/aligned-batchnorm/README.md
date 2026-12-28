# Aligned TT-XLA BatchNorm

`--candidate aligned-batchnorm` targets TT-MLIR `7dfb8586` and TT-Metal
`cffd1752`. Use the [one-step preset](../../../benchmarks/presets/alignment-batchnorm.json)
with the standard wheel workaround and no precision patches.

- The pinned [TT-MLIR 03](../../fixes/tt-mlir/03-batch-norm/README.md) keeps
  each layer's writable buffers distinct. `aligned-cnn` already contains
  this fix; the two sets cannot be combined.
- TT-Metal exposes the population variance before the running-statistics
  correction. Public `ttnn::batch_norm` retains its sample variance update.
- The TT-MLIR runtime uses the new helper for unit-momentum training. The
  pinned StableHLO lowering uses this mode to return batch statistics.
  The TT-XLA wheel adapter corrects running variance once. Other momentum
  values and inference retain the existing runtime path.

Unit momentum is a convention here. A direct TTNN training graph with
momentum 1 also takes the saved-statistics path. This candidate is limited
to aligned TT-XLA. The StableHLO regression checks absolute error because
correlation cannot distinguish variance from twice that variance.
See the [fix guide](../../fixes/README.md#batchnorm-and-upgrades).

**Performance:** Untimed. The [two-layer diagnostic](../../../docs/stack-alignment.md#matched-validation)
improved from 7/20 to 20/20 checks. All four parameter gradients matched
exactly. The standard build
reproduced double correction and shared buffers. The shared-buffer lowering
test passed with `ttmlir-opt` and `FileCheck`. The [StableHLO device regression](tt-mlir/04-save-population-variance.patch)
now parametrises `target` as required by the pinned pytest collector.
With the same test graph and compiler, the unmodified aligned runtime and
Metal failed the variance check (maximum error 4.0, limit 0.01); the patched
pair passed. Only test registration changed. Saved suites retain the
original patch hash. See [matched results](../../../docs/optimisations.md#aligned-batchnorm).
Retire the fixes when upstream preserves distinct saved tensors and population
variance through backward, with one correction in running updates. Verify
both the diagnostic and affected training workloads.
