# TT-XLA standard fixes

## TT-XLA 01

[Wheel adapter](01-batch-norm-wheel.patch) corrects functional BatchNorm
in both TT compiler modes on TT-XLA `9570c9b7` with the
[default wheel](../../../docs/setup.md#ubuntu-2404-source-build).
Checking the wheel's exact revision (`ed8a445`) avoids double correction on
[patched source builds](../pytorch-xla/README.md). Eager calls outside the
compiler are unaffected.

**Regression:** `test_batch_norm_running_variance` checks running statistics
and gradients in both modes. See [BatchNorm and upgrades](../README.md#batchnorm-and-upgrades).
**Performance:** Unmeasured.
