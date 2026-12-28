# Next steps

Phases 1–2 established the [baselines and initial P1–P6 results](../optimisations.md).
Prioritise reference TT-XLA training and inference on [Focus](../../benchmarks/README.md#benchmark-tiers).
Use the [verified shared level 1 settings](../optimisations.md#shared-tt-xla-verification)
as the working baseline. Keep level 0 as the original reference.

## Integration

Leave [campaign `73db3593`](../optimisations.md#native-backward-diagnostics)
paused before `reference-folding`. Preserve capture history, `revisions.lock`
and the [three isolated configurations](../stack-alignment.md#configurations).
Keep reference TT-XLA as the default and precision patches opt-in.

Both [BatchNorm captures](../optimisations.md#aligned-batchnorm) are complete.
The [StableHLO device regression](../../patches/candidates/aligned-batchnorm/README.md)
also passed. Keep `aligned-batchnorm` opt-in pending matched validation
on an affected training workload. Keep aligned TT-XLA
and TT-Crank as separate compatibility checks.

## Phase 3: native training correctness

Use [operator and layer checks](../../benchmarks/README.md#quick-correctness-checks)
for routine correctness work. Confirm on affected networks before promotion.
Review gradient failures before comparing timings. Reserve Full for milestones
across both frontends.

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

## Phase 4: shared TT-XLA optimisation

Target 95% lower median step span than reference TT-XLA Performance level 0
for each Focus workload, separately for training and inference. Apply one
configuration across models. Keep BF16, HiFi4, FP32 accumulation, native
gradients and strict checks. The [native option searches](../optimisations.md#focus-native-option-searches)
and [single-worker verification](../optimisations.md#shared-tt-xla-verification)
leave substantial gaps to the target.

1. **Layout conversions.** Trace the [remaining costs](../optimisations.md#level-1-fusion-and-layout)
   to producers and consumers. Prioritise redundant permutations, padded
   tilization and reshapes. Preserve rounding and saved backward values.
2. **Fusion.** Keep [fused attention at HiFi4/FP32](../optimisations.md#fused-attention-precision)
   in further trials. Training still saves softmax probabilities; investigate
   which kernels can return the intermediates needed by native backward.
   Isolate the [binary activation gradient failure](../optimisations.md#fusion-experiments).
   Investigate ResNet-18 transpose-convolution validation independently.
3. **Layout search reliability.** Isolate the level 2 shard error and
   Transformer gradient mismatch, then recover timing coverage. Keep D2M
   disabled until its fusion assertion has regression coverage.
4. **Generalisation.** Screen shared candidates against level 1. Report
   individual regressions and the sum of model medians. Verify finalists
   with matched single-worker traces before Tune. Keep the [approval rules](../../AGENTS.md#correctness-performance-and-precision-patches)
   for optional patches and Full.

### Separate ResNet-18 inference study

Check performance candidates on ResNet-18 after focused tests. Use the multi-resolution campaign for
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
| 4G · Combinations | Apply each combination across resolutions. Verify effects in IR and dispatches; check L1 pressure and accuracy again. |
| 4H · Verification | [Confirm](../campaigns.md#screening-and-confirmation) with full traces, then verify controls and winners with one worker. Report cycles, gains over each reference, remaining gap, checks, fallbacks, timing coverage and RSS against reservations. |

Stop when the target is verified or the applicable settings are exhausted.
Keep resolution-specific findings separate from shared benchmark settings.

## Later phases

- **Phase 5 · Targeted optimisation:** use measured bottlenecks to decide
  whether remaining layout conversions, halo moves or dispatches justify a
  compiler change. Consider custom kernels only after checking native support.
- **Phase 6 · Validation:** test trained weights, real inputs, accuracy,
  multi-step convergence and physical hardware before making deployment claims.
