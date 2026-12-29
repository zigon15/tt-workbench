# Next steps

## Current priority: inference only

Use [candidate worktrees](../setup.md#grouped-worktrees) for targeted checks.
Reserve `bench` for accepted milestones and necessary integration checks.

Use `--inference-only` for routine [Focus and Tune benchmarks](../../benchmarks/README.md#benchmark-tiers).
Keep routine training sweeps on hold. Full milestones always cover both
inference and training. Preserve the earlier [TT-XLA inference baseline](../optimisations.md#full-tt-xla-inference-baseline).
For training bugs, use
[operator and layer checks](../../benchmarks/README.md#quick-correctness-checks).
Leave campaigns `73db3593` and `af62136e` paused.

Target **95% fewer median device-step cycles per Focus workload** against
reference TT-XLA Performance level 0. Screen against [shared level 1](../optimisations.md#shared-tt-xla-verification)
with one configuration across models, BF16, HiFi4, FP32 accumulation and
strict CPU checks. Keep D2M and optional precision changes off.

1. Trace [inference layout costs](../optimisations.md#level-1-fusion-and-layout)
   to their producers and consumers. Check whether adjacent operations can
   share layouts and eliminate permutations, padding or copies.
2. Isolate attention and GELU fusion against the [combined result](../optimisations.md#sdpa-config-validation).
   Check precision in compiler IR and device dispatches. Recover missing
   level 2 Transformer timings before comparing that configuration. Both
   Full controls missed one `BinaryNgDeviceOperation` on measured step 2.
3. [Confirm](../campaigns.md#screening-and-confirmation) passing candidates
   with matched single-worker traces before Tune. Report each regression
   and the sum of model medians. Follow the [approval rules](../../AGENTS.md#performance-changes-require-approval).

### Separate ResNet-18 inference study

**Wait for approval before launching this study.** Target 90% fewer cycles
at 32, 64 and 224 pixels against the [original controls](../optimisations.md#measured-resnet-18-inference).
Use one configuration across resolutions and keep these diagnostics separate
from shared defaults. Reuse valid controls, including CPU constants.

Test host NHWC packing, convolution blocking and buffering, split readers,
shard placement, halo reuse and layout search with the [existing controls](../optimisations.md#compiler-settings).
Measure CPU packing separately. Check actual grids, L1 use and resharding
before combining changes.

## Future opportunity: reduce training layout costs

Start with [ResNet-18's measured layout costs](../optimisations.md#resnet-18-correctness-iteration-cost).
The 77.2% share is diagnostic; the run failed gradient checks.

1. **Saved weights first.** Investigate keeping convolution weights compact
   across forward and backward. Avoid expanding each 3×3 kernel to a 32×32
   tile when a packed representation already exists.
2. **Weight gradients.** Keep gradients compact until readback and restore
   PyTorch's dimension order once. Revisit [P5](../../patches/archive/performance/p5-compact-gradients/README.md)
   only with a correct control and complete timing.
3. **Layout propagation and native backward.** Check whether adjacent kernels
   can share layouts, including saved attention intermediates. Preserve
   explicit rounding and verify all parameter and input gradients.
4. **Compilation.** Profile repeated layout queries separately from simulator
   execution. Preserve validation against live L1 allocations.

Resume routine training benchmarks once the affected backward paths pass
strict checks and a matched whole-model capture confirms lower layout cost
with complete timing and no fallbacks. Retain the separate 95% training
target against Performance level 0.

### Remaining correctness work

- Resolve weight type propagation and shard compatibility on the
  [isolated projection](../optimisations.md#resnet-18-projection) before
  full ResNet-18 confirmation.
- Verify [sliced convolution weight packing](../../patches/candidates/conv-sliced-weight-packing/README.md)
  with [halo capacity](../../patches/candidates/conv-halo-capacity/README.md). Require strict
  `alexnet_filter` gradients before confirming the
  [classifier correction](../optimisations.md#shard-fix-timing-controls)
  on full native backward. Investigate convolution rounding
  and [ReLU mask differences](../optimisations.md#native-backward-diagnostics).
- With the [aligned fixes](../stack-alignment.md#aligned-candidate-decisions)
  now standard, isolate the remaining singleton
  BatchNorm input-gradient discrepancy before resuming full training.
- Investigate [transposed block-sharded matmul](../optimisations.md#level-2-transformer-gradients)
  in ViT and Simple Transformer. Track the
  [binary activation mismatch](../optimisations.md#fusion-experiments) separately.

## Later validation

Verify [TT-Crank](../crank.md) BatchNorm and convolution backward directly.
Compare eager and regional execution with CPU across optimiser steps,
including loss, running buffers, gradients and parameter updates. Check
graph breaks, fallbacks and fusion in device traces. Validate trained
weights, real inputs, convergence and physical hardware before deployment claims.
