# Next steps

Phases 1–2 established the [baselines and initial P1–P6 results](../optimisations.md).
The next priority is to integrate TT-Crank and aligned TT-XLA, then make
custom PyTorch training work end to end. The ResNet-18 inference campaign
in Phase 4 needs separate approval.

## Integration

### 1. Preserve the reference and prepare `feat/tt-crank`

Let campaign `73db3593` finish the 224×224 ResNet-18 training report. Review
native gradients, CPU checks, fallbacks and peak host RSS against the RAM
reservation. Preserve the results and leave the campaign paused before
`reference-folding` starts.

Bring the staged `batchnorm_check` diagnostic into `feat/tt-crank`, then merge
the latest `main` into the branch without rewriting capture history. Keep the
original TT-XLA stack as the default and preserve `revisions.lock`. Pin aligned
TT-XLA and TT-Crank to matching TT-MLIR and TT-Metal revisions, with separate
builds and Python environments. Keep precision patches opt-in.

### 2. Check BatchNorm on aligned TT-XLA

Run the CPU regression first. Allow **at most two new simulator captures**
for integration. Use one worker, batch 2, 32 channels, 1×1 inputs, BF16,
HiFi4, FP32 accumulation and optimisation level 0. Run one native backward
step without warm-up, device timing, NoC capture or precision patches.

1. Run `batchnorm_check` without optional patches. Compare both layers’
   training outputs, saved means and inverse standard deviations, running
   buffers, evaluation outputs and gradients against eager CPU. Inspect the
   generated IR for shared writable buffers and check for CPU fallbacks.
   **If it passes, proceed to the merge checks.**
2. Only if the variance defect reproduces, repeat once with an isolated
   [candidate](../../patches/README.md) under identical settings. Preserve
   population variance for normalisation and backward. Apply Bessel’s
   correction once to running variance and retain public TT-NN behaviour.
   Keep the candidate opt-in until its regression tests and a later check
   on an affected workload pass.

Investigate other failures using the saved evidence. Skip a new reference
capture and defer full-model runs, batch-size sweeps and performance confirmation.

### 3. Verify and merge

Run host regression tests and lint, then validate the
[campaigns](../../benchmarks/README.md#campaigns). Verify that Workbench and
Trace Explorer select all three configurations and distinguish results by
frontend and stack revision. Once these checks pass, merge `feat/tt-crank`
into `main` and repeat the host and configuration checks there.

## Phase 3: native training correctness

### TT-Crank: custom PyTorch training

1. **Eager execution.** Load custom PyTorch models through Workbench. Train
   for several optimiser steps and compare loss, gradients and parameter
   updates against eager CPU at each step.
2. **Operator coverage.** Prioritise native BatchNorm training and convolution
   backward. Report unsupported operators, CPU fallbacks and graph breaks in
   Trace Explorer. Verify saved statistics, running buffers and gradients
   directly on TT-Crank even if the aligned TT-XLA check passes.
3. **Optional compilation.** Extend regional `torch.compile` execution around
   Python control flow. Trace compiled dispatches back to source, verify
   fusion in compiler IR and device traces, and compare results with eager
   execution. Consider deferred eager execution only if measured gaps remain.

### TT-XLA: CNN gradient investigation

Independently isolate [reduction ownership](../../patches/candidates/reduction-shards/README.md)
and [BF16 rounding](../../patches/candidates/bf16-roundtrip/README.md) with
native backward. Keep optional precision experiments deferred. Promote fixes
only after their regressions and affected workloads pass.

## Phase 4: ResNet-18 inference tuning

Target **90% lower median device span** than the original ResNet-18 inference
control at each size. Prepare a new [campaign](../campaigns.md) because
`5740e31c` was cancelled. **Wait for approval before launching benchmarks.**
Use BF16, HiFi4, FP32 accumulation, CPU constants and strict checks. Leave
D2M and precision patches off. Use existing kernels and [controls](../optimisations.md#compiler-settings).

| Stage | Trials and decision |
|---|---|
| 4A · References | At 32, 64 and 224 pixels, reproduce the original controls, fastest standard settings and [patched winners](../optimisations.md#measured-resnet-18-inference). Keep the residual guard where previously used. Check the extended build with new overrides off. |
| 4B · Input (P12) | Compare NCHW with host-packed NHWC at 224, first with native folding and then with both buffers and activation fusion. Check the first permutation and report CPU packing separately. Extend to smaller inputs if promising. |
| 4C · Convolution (P7–P9) | At 32 and 64, combine full inner dimension with double buffering (P7). Vary block heights and eligible width divisors (P8). At 224 compare automatic, enabled and disabled split readers on eligible height shards (P9). |
| 4D · Placement (P10, P13) | Compare default, block, height, width and `auto-grid` ranking (P10). Test skipping halo reallocation (P13). Inspect actual grids, moves, resharding and memory. |
| 4E · Layout search (P11) | Vary optimiser beam width, layout count, L1 budget, row-major candidates and DRAM saving. Combine promising settings with the winning grid policy. |
| 4F · Executor | Compare metadata and default execution separately. Test disabling AOTAutograd, metadata lazy execution and constant input placement. Separate host latency from device span. |
| 4G · Combinations | Combine passing changes per resolution. Verify effects in IR and dispatches; check L1 pressure and accuracy again. |
| 4H · Verification | [Confirm](../campaigns.md#screening-and-confirmation) with full traces, then verify controls and winners with one worker. Report cycles, gains over each reference, remaining gap, checks, fallbacks, timing coverage and RSS against reservations. |

Stop when the target is verified or the applicable settings are exhausted.
With separate approval, compare Simple Transformer and ViT inference and
native training. Check native attention fusion, saved backward inputs,
layout conversions and dispatch gaps before proposing new fusion work.

## Later phases

- **Phase 5 · Targeted optimisation:** use measured bottlenecks to decide
  whether remaining layout conversions, halo moves or dispatches justify a
  compiler change. Consider custom kernels only after checking native support.
- **Phase 6 · Validation:** test trained weights, real inputs, accuracy,
  multi-step convergence and physical hardware before making deployment claims.
