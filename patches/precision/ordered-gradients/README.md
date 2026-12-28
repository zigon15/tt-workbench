# Ordered native gradients

This extension targets the [remaining ResNet-18 gradient mismatches](../training-forward/README.md#results).
Select `training-forward` first; compare `forward` and `ordered` in the
[native gradient campaign](../../../benchmarks/campaigns/native-gradient-validation.json).

- [TT-XLA](tt-xla/01-backward-reductions.patch) orders classifier and channel
  reductions and rounds residual joins to BF16. AOTAutograd still emits
  `aten.convolution_backward`.
- [TT-MLIR](tt-mlir/01-ordered-contractions.patch) uses `cumsum` for selected
  batch-two BF16 NCHW and HWNC convolutions. It rounds columns to BF16, folds
  3×3 taps in PyTorch `Unfold2d.cpp` order and stores BF16 between images
  for filter gradients. Shape guards bound logical products only; padding and
  compiler scratch may increase memory.

**Performance:** Unmeasured on device.
[CPU tests](../../../tests/test_ordered_gradients.py) check packing and the
FP32 scan. Standard TT-MLIR failed all three rewrite cases as expected and
passed the batch-one control. Device validation is pending.
