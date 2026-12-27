# Ordered native gradients

In [campaign `1be19d7b`](../training-forward/README.md#results), every
ResNet-18 ReLU output matched eager BF16, yet the gradient error grew
towards the input. Nine parameter tensors failed strict elementwise checks.
The pinned CPU and simulator accumulate dot products and overlapping
convolution windows in different orders.

## Precision changes

- [TT-XLA](tt-xla/01-backward-reductions.patch) uses the ordered FP32
  classifier reduction from `training-forward`, a width reduction for
  per-channel FP32 sums and explicit BF16 rounding at residual joins.
  AOTAutograd still emits `aten.convolution_backward` and PyTorch/XLA
  still lowers its input and filter gradients.
- [TT-MLIR](tt-mlir/01-ordered-contractions.patch) handles selected static
  batch-two BF16 NCHW and HWNC convolutions before channel-last conversion.
  It accumulates channel products with TT-NN `cumsum`, rounds the columns
  to BF16, and folds overlapping 3×3 taps in the order used by PyTorch's
  contiguous `Unfold2d.cpp` implementation. A separate pattern computes
  per-image filter gradients and preserves the BF16 store between images.
  It leaves the single-image case, unsupported shapes and other dtypes alone.

These changes use existing device operations and can require substantial
temporary memory. The shape guards bound logical products, not physical
padding or compiler scratch space. The CPU reference is specific to the
pinned PyTorch kernels. Both patches are experimental.

## Validation

From a clean [simulator checkout](../../../docs/reference.md#blackhole-simulator-and-tt-xla):

```sh
uv run tt-profile campaign validate benchmarks/campaigns/native-gradient-validation.json
uv run tt-profile campaign run benchmarks/campaigns/native-gradient-validation.json --background
```

Use `--precision-patch training-forward` before `--precision-patch ordered-gradients`.
This comparison runs one unprobed BF16 step
with native backward, device timing and no NoC. Check all parameters and
the input, XLA fallbacks, timing coverage, generated IR and host RSS.
The [CPU tests](../../../tests/test_ordered_gradients.py) model the FP32
device scan and check packing against native backward. The MLIR tests
exercise both convolution forms, the stem filter and a batch-one control.
The standard TT-MLIR compiler failed all three new rewrite checks as
expected and passed the batch-one control. Keep the precision change
optional and measure device cost alongside numerical agreement.
