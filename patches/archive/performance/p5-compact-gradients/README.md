# p5-compact-gradients · Inconclusive

[TT-MLIR](tt-mlir/01-compact-returned-conv-gradients.patch) transposed
the final weight-gradient matrix before restoring row-major OIHW to avoid
padding each small kernel to a full tile.

**Performance:** [ResNet-18 64×64 native BF16 training](../../../../docs/optimisations.md#workbench-optimisations)
failed strict checks on both builds. The control missed two backward timings
and the patched build missed 69. Neither provides a reliable speed comparison.

**Replacement:** Keep native gradient layouts. Revisit when the control
passes strict gradient checks and both traces have complete timing.
