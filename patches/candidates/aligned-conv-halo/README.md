# Halo capacity for large convolution gradients

**Candidate · TT-MLIR · aligned TT-XLA, TT-MLIR `4c8412231485`.**
Prevent a tile spanning adjacent images from exceeding the circular buffer page limit.

## Problem

ResNet-18 224×224 backward (`763f9c74`) requires 103,040 pages in buffer
1, above 65,535. TTIR `%867` computes the first filter gradient: the three
RGB channels become independent images. With 49 output positions per
image, a 32-position tile can cover parts of two images. One padded image
is only 229×229 = 52,441 pages.

## Solution

The [pin](fixes.json) reuses the [reference batch split](../../fixes/conv-halo-capacity/README.md#solution).
Split only if a crossing tile exceeds the limit and each image fits.
Apply with [sliced packing](../aligned-sliced-packing/README.md) for
correct filter strides. No model-specific conditions.

## Validation

The embedded `halo_batch.mlir` checks crossing tiles, capacity boundaries,
oversized inputs, tile-aligned controls and CPU fallback. The [filter
suite](../../../benchmarks/presets/aligned-input-filters.json) isolates
both input convolutions at level 1 with native gradients.
Both compiler modes passed after the change. The [combined results](../../../docs/optimisations.md#aligned-input-filters)
show recovered ResNet-18 execution. Both isolated gradients matched the
unpatched level 0 control exactly, including 700 existing elementwise
errors. The 224×224 full model returned all gradients but failed direction.

## Performance

**Untimed · high risk.** Per-image slices, repeated convolutions and a
concatenation can add traffic and temporary memory. The combined AlexNet
filter check used 77 calls versus 49 with packing alone, at the same
tracked peak. This filter also ran without the split.

## Limitations

The [reference restrictions](../../fixes/conv-halo-capacity/README.md#limitations)
apply, including static BF16, unit stride, no bias or grouping and at
most 32 images. A successful split alone does not verify the gradient.
