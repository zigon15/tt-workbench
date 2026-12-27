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
