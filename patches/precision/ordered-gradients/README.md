# Ordered native gradients

**Opt-in · reference TT-XLA and TT-MLIR.** Requires `training-forward` first.

## Problem

Matching forward ReLU masks still left [nine ResNet-18 parameter tensors](../training-forward/README.md#results)
outside strict limits. Backward accumulates several contributions to each
weight. Rounding the first image's contribution before adding the second
can give a different answer from rounding their combined FP32 sum once.

## Solution

- [TT-XLA](tt-xla/01-backward-reductions.patch) orders classifier and channel
  reductions and rounds residual joins to BF16. AOTAutograd still emits
  `aten.convolution_backward`.
- [TT-MLIR](tt-mlir/01-ordered-contractions.patch) uses `cumsum` for selected
  batch-two BF16 NCHW and HWNC convolutions. It rounds columns to BF16, folds
  3×3 taps in PyTorch `Unfold2d.cpp` order and stores BF16 between images
  for filter gradients. Shape guards bound logical products only; padding and
  compiler scratch may increase memory.

## Performance

**Unmeasured · high risk.** Scans materialise intermediate products
and limit parallel accumulation. Multiple conversions can increase
dispatch count and memory traffic.

## Validation

[CPU tests](../../../tests/test_ordered_gradients.py) check packing and the
FP32 scan. Standard TT-MLIR failed all three rewrite cases as expected and
passed the batch-one control. The [native gradient campaign](../../../benchmarks/campaigns/native-gradient-validation.json)
compares `forward` and `ordered`. Device gradient quality remains unverified.
