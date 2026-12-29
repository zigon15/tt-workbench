# Next steps

## Current priority: model correctness

Resolve [inference and training issues](../../notes.md#top-priority-model-correctness-at-optimisation-levels-0-1-and-2)
for every model at optimisation levels 0, 1 and 2 before further tuning.
Use consistent settings across models at each level. Track compilation
and runtime failures, CPU fallbacks, strict output checks and native
gradient checks separately by model, mode and level. Prioritise execution
failures and poor gradient direction or magnitude, including individual
tensors. Track unsupported frontend levels as coverage gaps.

Use the [transpose layer checks](../optimisations.md#transpose-layout-checks)
and [level 2 Transformer and ViT checks](../optimisations.md#sharded-matmul-readers)
as controls. Track the optional [binary activation mismatch](../optimisations.md#fusion-experiments)
separately. The [resolution checks](../model-correctness.md#resnet-18-resolution-checks)
show direction loss even at 224 pixels. Prioritise that case over the
two-sample BatchNorm edge case. Distinguish changed forward activations
from errors first appearing in backward. For [AlexNet](../model-correctness.md#alexnet-training),
check the first hidden classifier divergence before the input filter.

The [kernel improvement backlog](kernel_improvements.md) tracks possible
replacements for correctness workarounds.

For [compiled TT-Crank](../model-correctness.md#tt-crank-results), start
with spatial indexing, the only inference blocker. Check the failed
backward operations in isolation. Verify saved statistics, pooling
indices and gradient routing before broadening [level support](../../notes.md#tt-crank).

## Deferred numerical issues

Defer these investigations to avoid costly precision changes and repeated
full-model runs. Retain strict failures and reconsider if per-layer direction,
gradient magnitude or training stability deteriorates.

- **Convolution rounding and ReLU masks.** On the [aligned block](../optimisations.md#aligned-convolution-isolation)
  `db2538eb`, parameter cosine / norm ratio was 0.99735 / 0.99896.
  Even with FP32 destination registers, a partial sum spilled to BF16
  can change a near-zero activation's sign and switch its gradient off.
  Probe before each gate and test wider storage only for affected spills
  if L1 permits. Prior [FP32 trials](../../patches/archive/README.md)
  introduced new mask errors. The small-block result does not generalise:
  [full ResNet-18 at 64×64](../optimisations.md#native-backward-diagnostics)
  previously reached only 0.89458 cosine in a reference comparison.
- **[Reference AlexNet backward](../optimisations.md#alexnet-backward-errors).**
  `5284537d` had 15/17 strict gradient failures but an aggregate cosine /
  norm ratio of 0.99858 / 0.99904. The first filter's weight cosine was
  lower (0.97563). Compare pre-activation, mask and incoming/outgoing
  gradients at `classifier.3`, then pooling indices and bias reductions.
  Correct the first proven rounding or routing error; the first failing
  classifier matmul uses a non-transposed left operand.
- **[Singleton BatchNorm](../optimisations.md#aligned-singleton-batchnorm).**
  `b210b3bf` and `d00adc71` retained six strict input-gradient errors per
  seed, but input cosine was 0.999993 and 0.999982, with norm ratios
  1.00014 and 0.99886. FX expects FP32 saved statistics; StableHLO squares
  the inverse standard deviation in BF16 before widening. Test preserving
  the expected dtype through the forward/backward boundary and squaring
  in FP32. Check cancellation on two samples and a spatial control.

## Future opportunity: reduce training layout costs

Start with [ResNet-18's measured layout costs](../optimisations.md#resnet-18-correctness-iteration-cost).
The 77.2% share is diagnostic; the run failed gradient checks.

- [ ] Keep saved convolution weights and gradients compact. Reuse packed
  weights across forward and backward, avoiding 32×32 expansion of 3×3
  kernels. Restore PyTorch's gradient dimension order once at readback.
  Revisit [P5](../../patches/archive/performance/p5-compact-gradients/README.md)
  only with a correct control and complete timing.
- [ ] Investigate layout propagation and repeated compiler queries. Check
  whether adjacent kernels can share layouts, including saved attention
  intermediates. Preserve explicit rounding and check native gradients.
  Profile layout queries separately from simulator execution and retain
  validation against live L1 allocations.

Resume routine training benchmarks once the affected backward paths pass
strict checks and a matched whole-model capture confirms lower layout cost
with complete timing and no fallbacks. Retain the separate 95% training
target against Performance level 0.

## Later validation

Compare eager and regional execution with CPU across optimiser steps,
including loss, running buffers, gradients and parameter updates. Check
graph breaks, fallbacks and fusion in device traces. Validate trained
weights, real inputs, convergence and physical hardware before deployment claims.
