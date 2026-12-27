# Next steps

## Integration

1. Merge in the tt-clank branch onto main
   - Confirm the branch name before merging. The local TT-Crank branch is `feat/tt-crank`.
2. Verify the merged profiler and Trace Explorer. Run regression tests and
   validate the [campaigns](../../benchmarks/README.md#campaigns). Keep TT-Crank
   and TT-XLA results separate by backend and stack revision.

## Phases 1–3: baseline and correctness

Phases 1–2 established the [baselines and initial P1–P6 results](../optimisations.md).
Phase 3 training validation remains open independently of inference:
isolate [reduction ownership](../../patches/candidates/reduction-shards/README.md)
and [BF16 rounding](../../patches/candidates/bf16-roundtrip/README.md) with native
backward. Keep optional precision experiments deferred. Promote fixes only
after their regressions and affected workloads pass.

## Phase 4: compiler and runtime tuning

Target **90% lower median device span** than the original ResNet-18 inference
control at each size. Prepare a new [campaign](../campaigns.md) because
`5740e31c` was cancelled. **Wait for approval before launching benchmarks.**
Use BF16, HiFi4, FP32 accumulation, CPU constants and strict checks. Leave
D2M and precision patches off. Use existing kernels and [controls](../reference.md#compiler-settings).

| Stage | Trials and decision |
|---|---|
| 4A · References | At 32, 64 and 224 pixels, reproduce the original controls, fastest standard settings and [patched winners](../optimisations.md#measured-resnet-18-inference). Keep the residual guard where previously used. Check the extended build with new overrides off. |
| 4B · Input (P12) | Compare NCHW with host-packed NHWC at 224, first with native folding and then with both buffers and activation fusion. Check the first permutation and report CPU packing separately. Extend to smaller inputs if promising. |
| 4C · Convolution (P7–P9) | At 32 and 64, combine full inner dimension with double buffering (P7). Vary block heights and eligible width divisors (P8). At 224 compare automatic, enabled and disabled split readers on eligible height shards (P9). |
| 4D · Placement (P10, P13) | Compare default, block, height, width and `auto-grid` ranking (P10). Test skipping halo reallocation (P13). Inspect actual grids, moves, resharding and memory. |
| 4E · Layout search (P11) | Vary optimiser beam width, layout count, L1 budget, row-major candidates and DRAM saving. Combine promising settings with the winning grid policy. |
| 4F · Executor | Compare metadata and default execution separately. Test disabling AOTAutograd, metadata lazy execution and constant input placement. Separate host latency from device span. |
| 4G · Combinations | Combine passing changes per resolution. Verify effects in IR and dispatches; check L1 pressure and accuracy again. |
| 4H · Verification | [Confirm](../profile-capture.md#screen-and-confirm-inference-variants) with full traces, then verify controls and winners with one worker. Report cycles, gains over each reference, remaining gap, checks, fallbacks, timing coverage and RSS against reservations. |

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

## TT-Crank and aligned TT-XLA

### Before merging `feat/tt-crank` into `main`

1. Let reference campaign `73db3593` finish the 224×224 ResNet-18 training
   report. Review native gradients, CPU checks, fallbacks and peak RSS against
   the reservation. Preserve the results and keep the campaign paused before
   `reference-folding` starts.
2. Bring the staged `batchnorm_check` diagnostic into `feat/tt-crank` and
   merge the latest `main` into the branch. Preserve capture history, the
   default TT-XLA stack and `revisions.lock`. Keep aligned TT-XLA and TT-Crank
   on matching TT-MLIR and TT-Metal revisions with separate builds and Python
   environments. Keep precision patches opt-in.
3. Complete the focused check below. Run host tests and lint, validate the
   campaigns and verify stack selection in Workbench and Trace Explorer.
   Then merge and repeat the [integration checks](#integration) on `main`.

### BatchNorm: at most two new simulator captures

Run the CPU regression first. Use one worker and one native backward step
without warm-up, device timing or NoC capture. Use BF16, HiFi4, FP32
accumulation and optimisation level 0. Keep precision patches off.

1. Run `batchnorm_check` on aligned TT-XLA without optional patches. For both
   layers (batch 2, 32 channels, 1×1), compare training output, saved mean and
   inverse standard deviation, running buffers, evaluation output and gradients
   against eager CPU. Inspect the generated IR for shared writable buffers
   and check for CPU fallbacks. **Stop if it passes.**
2. Only if the variance defect reproduces, repeat once with an isolated
   [candidate](../../patches/README.md) and identical settings. Preserve
   population variance for normalisation and backward, apply Bessel’s correction
   once to running variance and retain public TT-NN behaviour. Keep the fix
   opt-in until regression tests and a later affected workload pass.

Skip a new reference-stack capture. Defer full-model runs, batch-size sweeps
and performance confirmation. The CNN investigation continues separately.

### TT-Crank training priorities

1. Load custom PyTorch models through Workbench and run complete eager
   training loops. Check loss, gradients and parameter updates against CPU
   across multiple optimiser steps.
2. Prioritise native BatchNorm training and convolution backward. Report
   unsupported operators, CPU fallbacks and graph breaks in Trace Explorer.
3. Extend optional regional `torch.compile` execution around Python control
   flow. Resolve source attribution for compiled dispatches and verify
   automatic fusion in compiler IR and device traces. Consider deferred
   eager execution only if measured gaps remain.
