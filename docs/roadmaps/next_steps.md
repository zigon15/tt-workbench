# Next steps

## Current priority: model correctness

Resolve [active failures](../../notes.md) before tuning. Use the [aligned matrix](../model-correctness.md#aligned-baseline--39fc875) for compiled inference and native training at levels 0–2. Regional graph breaks remain outside that coverage. Apply [known issue criteria](../known_issues.md) before reopening a finding.

Track execution, fallback, strict output and gradient results separately. Use the [transpose](../operator-results.md#transpose-layout-checks) and [attention](../operator-results.md#sharded-matmul-readers) controls for layout changes. Keep the [binary activation mismatch](../focus-results.md#fusion-experiments) separate.

## Inference

Use shared level 1 as the baseline. [Crank checks](../../notes.md#test-crank-performance-candidates) cover indexing, tiling and pooled layouts. The [kernel backlog](kernel_improvements.md) ranks native alternatives to correctness guards.

## Future opportunity: reduce training layout costs

Start with [ResNet-18's measured layout costs](../operator-results.md#resnet-18-correctness-iteration-cost). The 77.2% share is diagnostic; the run failed gradient checks.

- [ ] Keep saved convolution weights and gradients compact. Reuse packed weights across forward and backward, avoiding 32×32 expansion of 3×3 kernels. Restore PyTorch's gradient dimension order once at readback. Revisit [P5](../../patches/archive/performance/p5-compact-gradients/README.md) only with a correct control and complete timing.
- [ ] Investigate layout propagation and repeated compiler queries. Check whether adjacent kernels can share layouts, including saved attention intermediates. Preserve explicit rounding and check native gradients. Profile layout queries separately from simulator execution and retain validation against live L1 allocations.

Resume routine training benchmarks once the affected backward paths pass strict checks and a matched whole-model capture confirms lower layout cost with complete timing and no fallbacks. Retain the separate 95% training target against Performance level 0.

## Later validation

Compare eager and regional execution with CPU across optimiser steps, including loss, running buffers, gradients and parameter updates. Check graph breaks, fallbacks and fusion in device traces. Validate trained weights, real inputs, convergence and physical hardware before deployment claims.
