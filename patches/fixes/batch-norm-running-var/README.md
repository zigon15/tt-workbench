# BatchNorm running variance

**Standard · reference and aligned TT-XLA.** Correct the running variance
when training with the pinned PyTorch/XLA wheel or a reference source build.

## Problem

The wheel updates running statistics with population variance. PyTorch
expects sample variance for this update. Correcting the entire running
buffer would also rescale earlier batches.
For samples `[1,3]`, normalisation uses variance 1, but the batch contributes
variance 2 to the running estimate.

## Solution

The [wheel adapter](tt-xla/01-batch-norm-wheel.patch) corrects functional BatchNorm
in both TT compiler modes with the [default wheel](../../../docs/setup.md#ubuntu-2404-source-build).
Unit momentum exposes batch statistics; the adapter applies the sample
correction once when blending the new variance into the running buffer.
The exact wheel revision check (`ed8a445`) avoids double correction with
[patched source builds](pytorch-xla/01-batch-norm-running-var.patch).
The source lowering at [PyTorch/XLA `ed8a445`](https://github.com/pytorch/xla/blob/ed8a445/torch_xla/csrc/tensor_methods.cpp#L2400-L2405)
scales only the new variance by `N / (N − 1)` before blending.
This leaves native output and saved backward state intact. Inference,
non-XLA inputs, a single value per channel and eager calls outside the
compiler keep their existing path.

## Performance

**Unmeasured · low risk.** The adapter adds per-channel arithmetic to
blend the buffers. Separate dispatches can matter on very small layers.

## Validation

`tests/torch/training/test_batch_norm.py::test_batch_norm_running_variance`
checks statistics and gradients in both modes.
The source regression `test/eager/test_eager.py::Eager::test_batch_norm_running_variance`
checks BF16 output and running statistics at widths 1 and 4.

## Upstream status

Follow the
[upgrade checks](../README.md#batchnorm-and-upgrades) before removing
each correction when the corresponding upstream build passes its regression.
