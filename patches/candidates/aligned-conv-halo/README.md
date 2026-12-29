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

## Performance

**Untimed · high risk.** Per-image slices, repeated convolutions and a
concatenation can add dispatches, traffic and temporary memory.

## Limitations

The [reference restrictions](../../fixes/conv-halo-capacity/README.md#limitations)
apply, including static BF16, unit stride, no bias or grouping and at
most 32 images. A successful split alone does not verify the gradient.
