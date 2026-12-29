# TT-XLA 01 · BatchNorm running variance with the pinned wheel

**Standard · reference and aligned TT-XLA.** Correct the running variance
when training with the pinned PyTorch/XLA wheel.

## Problem

The wheel updates running statistics with population variance. PyTorch
expects sample variance for this update. Correcting the entire running
buffer would also rescale earlier batches.

## Solution

The [wheel adapter](01-batch-norm-wheel.patch) corrects functional BatchNorm
in both TT compiler modes with the [default wheel](../../../../docs/setup.md#ubuntu-2404-source-build).
Unit momentum exposes batch statistics; the adapter applies the sample
correction once when blending the new variance into the running buffer.
The exact wheel revision check (`ed8a445`) avoids double correction with
[patched source builds](../../pytorch-xla/01-batch-norm-running-var/README.md).
This leaves native output and saved backward state intact. Inference,
non-XLA inputs, a single value per channel and eager calls outside the
compiler keep their existing path.

## Performance

**Unmeasured · low risk.** The adapter adds per-channel arithmetic to
blend the buffers. Separate dispatches can matter on very small layers.

## Validation

`tests/torch/training/test_batch_norm.py::test_batch_norm_running_variance`
checks statistics and gradients in both modes.

## Upstream status

Follow the
[upgrade checks](../../README.md#batchnorm-and-upgrades) before removing
the adapter when the installed wheel returns the correct running variance.
