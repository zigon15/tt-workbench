# Conv2d gradients in compiled Crank graphs

**Standard · TT-Crank / TT-MLIR · aligned level 0.** Lower native Conv2d backward.

## Problem

Crank lowers convolution in forward but rejects `aten.convolution_backward` for both the 1×1 Tiny CNN and the 3×3 residual block.

## Solution

[Lower requested gradients](tt-mlir/01-conv-backward.patch) independently. Input gradients use reversed filters or transposed convolution. For filter gradients, exchange batch and channel roles and use forward stride as dilation. Account for omitted trailing pixels before computing the filter. Bias gradients reduce over batch and spatial axes.

## Validation

`test_conv2d_backward.py` checks sparse 1×1 and 3×3 kernels at strides one and two. See the [compiled controls](../../../docs/model-correctness.md#tt-crank-results). All four direct cases passed exact checks. The [Tiny CNN check](../../../docs/crank.md#compiled-operator-checks) returned all gradients and matched the XLA level 0 capture exactly. See [model integration](../../../docs/crank.md#native-training-integration) for the residual, encoder-decoder and larger CNN checks.

## Performance

**Untimed · moderate risk.** Weight preparation, permutation and intermediate storage can be expensive for large spatial dimensions.

## Limitations

Ordinary ungrouped 2D convolutions with unit dilation. Grouped, transposed and dilated forward operations remain outside scope.

## Upstream status

The aligned pin lacks this lowering. Remove when native Crank passes the four gradient cases and matches the verified small CNN tensors.
