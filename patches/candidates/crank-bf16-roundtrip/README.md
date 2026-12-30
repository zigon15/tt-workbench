# Preserve BF16 rounding on Crank

**Candidate · aligned TT-MLIR · compiled TT-Crank level 0.**

## Problem

Training BatchNorm centres a 1×1 image on a rounded mean. TTIR emitted
the FP32 → BF16 → FP32 casts, but TTNN subtracted the original mean.
At two samples per channel this changes the variance and input gradient.

## Solution

Use the [TTIR and TTNN guard](tt-mlir/06-bf16-roundtrip.patch) from
[reference XLA](../../fixes/bf16-roundtrip/README.md) unchanged.
Keep lossless widening eligible for folding. The existing layout conversion
guard covers `to_tensor_spec`, not adjacent typecasts.

## Performance

Moderate risk: retaining casts adds dispatches and memory traffic.
See [before and after](../../../docs/crank.md#batchnorm-saved-statistics)
for the observed calls and temporary storage. No device timing.

## Validation

`preserve_bf16_roundtrip.mlir` failed in both dialects on the control
and passed with the guard, including the lossless widening control.
With the [BatchNorm revision](../crank-batch-norm/README.md), `1e63fb2b`
resolved all 15 failing elements from `c30ebd48` and passed both spatial
controls.
The [ResNet-18 comparison](../../../docs/crank.md#resnet-18-isolation)
holds BatchNorm fixed and confirms that forward uses the rounded
inverse standard deviation. Whole-model gradient direction remains
poor despite [80 passing local checks](../../../docs/crank.md#local-batchnorm-and-relu-checks).

## Limitations

Only FP32 → BF16 → FP32. No claim for other narrowing sequences or
aligned TT-XLA execution.
