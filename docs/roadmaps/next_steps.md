# Next steps

## Current priority: model correctness

Resolve [active inference and training issues](../../notes.md#top-priority-model-correctness-at-optimisation-levels-0-1-and-2)
at optimisation levels 0, 1 and 2 before further tuning. Check the
[known issues register](../known_issues.md) before reopening a finding.
Use consistent settings across models at each level. Track compilation
and runtime failures, CPU fallbacks, strict output checks and native
gradient checks separately by model, mode and level. Prioritise execution
failures and poor gradient direction or magnitude, including individual
tensors. Track unsupported frontend levels as coverage gaps.

Use the [transpose layer checks](../optimisations.md#transpose-layout-checks)
and [level 2 Transformer and ViT checks](../optimisations.md#sharded-matmul-readers)
as controls. Track the optional [binary activation mismatch](../optimisations.md#fusion-experiments)
separately.

The [kernel improvement backlog](kernel_improvements.md) tracks possible
replacements for correctness workarounds.

All eight [compiled TT-Crank fixes](../crank.md#candidate-decisions) are
standard. Track the [ResNet-18 gradient discrepancy](../crank.md#local-batchnorm-and-relu-checks)
separately from BatchNorm operator correctness.

### TT-Crank levels 1 and 2

Prioritise the [level 2 encoder-decoder regression](../model-correctness.md#direct-frontend-comparison).
Check `decoder_upsample` at 16×16 with the same build and verify scatter
placement before attributing the failure. Separate compiler mock activity
from device dispatches. Preserve [Tune](../model-correctness.md#tune-level-2-training-verification)
and [Tiny MLP](../optimisations.md#native-crank-optimisation-levels) results.
Remaining coverage: level 1 training outside Tiny MLP, level 2 Tiny CNN
and AlexNet training, inference at both levels and regional graph breaks.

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
