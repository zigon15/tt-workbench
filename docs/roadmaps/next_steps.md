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

The [compiled TT-Crank candidates](../crank.md#compiled-operator-checks)
recover the original level 0 execution failures. Review the
[candidate decisions](../crank.md#candidate-decisions) before broadening
[level support](#tt-crank-levels-1-and-2).

### TT-Crank levels 1 and 2

Use the [native compiler options](../optimisations.md#native-crank-optimisation-levels)
in compiled and regional execution. Keep level 0 as the default and
the only eager setting. Preserve existing level 0 requests and replay.

1. Permit the level in [profile validation](../../projects/profiler/src/profiler/config.py)
   and Trace Explorer. Keep XLA-only options disabled. Pass the selected
   level to [Crank](../../projects/profiler/src/profiler/frontends/crank.py)
   and pin HiFi4 and FP32 accumulation above level 0. Check the saved
   options for each forward and backward graph against the request.
2. Verify the unmodified mock on an isolated minimal compile. If the
   grid mismatch reproduces, bind the [generated P150 descriptor](../../projects/profiler/src/profiler/op_model.py)
   read-only at the actual TT-Metal path in [the worker](../../scripts/crank.sh).
   Check hashes, path precedence, standard and private builds, and
   compatibility with the timing firmware. Retain the compiler grid check.
3. Check Tiny MLP native training once per level on the same build,
   one worker, seed 7, one cold BF16 step without timing or NoC. Compare
   strict output and gradients, fallbacks, graph breaks and TTNN compute
   configuration. Confirm level 2 layout analysis on a sharding-capable
   shape if the minimal graph cannot show it. Verify preset and history
   round trips before extending the correctness campaign.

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
