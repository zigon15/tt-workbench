# Next steps

Phases 1–2 established the [baselines and initial P1–P6 results](../optimisations.md).
The next priority is to integrate TT-Crank and aligned TT-XLA, then make
custom PyTorch training work end to end. The ResNet-18 inference campaign
in Phase 4 needs separate approval.

## Integration

Leave [campaign `73db3593`](../optimisations.md#native-backward-diagnostics)
paused before `reference-folding`. Preserve capture history, `revisions.lock`
and the [three isolated configurations](../stack-alignment.md#configurations).
Keep reference TT-XLA as the default and precision patches opt-in.

Both [BatchNorm captures](../optimisations.md#aligned-batchnorm) are complete.
Keep `aligned-batchnorm` opt-in pending the StableHLO device regression and
matched validation on an affected training workload. Defer further simulator runs,
batch-size sweeps and performance confirmation.

Merge `feat/tt-crank` into `main` without rewriting history. Repeat host
tests, lint and [campaign validation](../../benchmarks/README.md#campaigns)
on `main`. Verify that Workbench and Trace Explorer still select all three
configurations and distinguish results by frontend and stack revision.

## Phase 3: native training correctness

Use [Focus](../../benchmarks/README.md#benchmark-tiers) for routine training
experiments and Tune to check promising combinations. Review gradient failures
before comparing timings. Reserve Full for milestones across both frontends.

For the three Focus models, target 95% lower median step span than reference
TT-XLA Performance level 0, independently for training and inference. Screen
applicable native compiler controls, then combine and verify promising changes.
Keep BF16, HiFi4, FP32 accumulation, native gradients and strict checks.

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

Check new patches on ResNet-18 first. Use the multi-resolution campaign for
the targets below and request inference explicitly for tiered comparisons.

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
