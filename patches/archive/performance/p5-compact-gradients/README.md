# p5-compact-gradients · Inconclusive

## Problem

Returning a small convolution filter gradient in tiled form can allocate
32×32 elements for each 1×1 or 3×3 kernel. Most of that space is padding.

## Solution

[TT-MLIR](tt-mlir/01-compact-returned-conv-gradients.patch) transposed
the final weight-gradient matrix before restoring row-major OIHW to avoid
padding each small kernel to a full tile.

## Validation

[ResNet-18 64×64 native BF16 training](../../../../docs/optimisations.md#workbench-optimisations)
failed strict checks on both builds with zero fallbacks. Parameter cosine
was 0.878 and norm ratio 1.015.

## Performance

**Inconclusive · moderate risk.** The matrix transpose can add traffic
even if it saves padding. The control missed two backward timings
and the patched build missed 69. Neither provides a reliable speed comparison.

## Retirement decision

Keep native gradient layouts. Revisit when the control
passes strict gradient checks and both traces have complete timing.
