# PyTorch/XLA 01 · BatchNorm running variance in source builds

**Standard · source-built PyTorch/XLA.** Fix the estimate used for later
inference while preserving the statistics needed by training.

## Problem

For a channel with samples `[1,3]`, the mean is 2 and population variance
is 1. PyTorch normalises this batch with 1 but contributes a sample variance
of 2 to the running estimate. The original lowering used 1 for both.

## Solution

The [source lowering](01-batch-norm-running-var.patch) multiplies the new
variance by `N / (N − 1)` before blending it with history. It corrects the batch
contribution to `running_var` while preserving population variance for
normalisation and backward. It targets [PyTorch/XLA `ed8a445`](https://github.com/pytorch/xla/blob/ed8a445/torch_xla/csrc/tensor_methods.cpp#L2400-L2405).
The [binary wheel](../../tt-xla/01-batch-norm-wheel/README.md) has a separate workaround.

## Performance

**Unmeasured · low risk.** The correction scales one value per channel.
An unfused implementation can add a small vector operation.

## Validation

`test/eager/test_eager.py::Eager::test_batch_norm_running_variance`
checks BF16 outputs and running statistics at widths 1 and 4 against PyTorch.

## Upstream status

Retire once upstream applies the correction exactly once and passes the
[BatchNorm upgrade checks](../../README.md#batchnorm-and-upgrades).
