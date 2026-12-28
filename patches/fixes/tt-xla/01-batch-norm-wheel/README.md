# TT-XLA 01 · BatchNorm running variance with the pinned wheel

The [wheel adapter](01-batch-norm-wheel.patch) corrects functional BatchNorm
in both TT compiler modes with the [default wheel](../../../../docs/setup.md#ubuntu-2404-source-build).
Unit momentum exposes batch statistics; the adapter applies the sample
correction once when blending the new variance into the running buffer.
The exact wheel revision check (`ed8a445`) avoids double correction with
[patched source builds](../../pytorch-xla/01-batch-norm-running-var/README.md).
Eager calls outside the compiler are unaffected.

**Regression:** `tests/torch/training/test_batch_norm.py::test_batch_norm_running_variance`
checks statistics and gradients in both modes. Follow the
[upgrade checks](../../README.md#batchnorm-and-upgrades) before removing
the adapter when the installed wheel returns the correct running variance.

**Performance:** Unmeasured.
