# PyTorch/XLA 01 · BatchNorm running variance in source builds

The [source lowering](01-batch-norm-running-var.patch) corrects the batch
contribution to `running_var` while preserving population variance for
normalisation and backward. It targets [PyTorch/XLA `ed8a445`](https://github.com/pytorch/xla/blob/ed8a445/torch_xla/csrc/tensor_methods.cpp#L2400-L2405).
The [binary wheel](../../tt-xla/01-batch-norm-wheel/README.md) has a separate workaround.

**Regression:** `test/eager/test_eager.py::Eager::test_batch_norm_running_variance`
checks BF16 outputs and running statistics at widths 1 and 4 against PyTorch.
Retire once upstream applies the correction exactly once and passes the
[BatchNorm upgrade checks](../../README.md#batchnorm-and-upgrades).

**Performance:** Unmeasured.
