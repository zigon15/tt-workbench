# PyTorch/XLA standard fixes

## PyTorch/XLA 01

[Source lowering](01-batch-norm-running-var.patch) corrects the batch
contribution to `running_var` while preserving population variance for
normalisation and backward. Applies to [source revision `ed8a445`](https://github.com/pytorch/xla/blob/ed8a445/torch_xla/csrc/tensor_methods.cpp#L2400-L2405).
The [binary wheel](../tt-xla/README.md) has a separate workaround.

**Regression:** `test_eager.py::test_batch_norm_running_variance` compares
running statistics with PyTorch. See [BatchNorm and upgrades](../README.md#batchnorm-and-upgrades).
**Performance:** Unmeasured.
