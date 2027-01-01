# BatchNorm mean rounding

**Standard · all builds.** Round Blackhole BF16 training means correctly when each image contributes one value per channel.

## Problem

At 1×1 each channel has one value per image. When the batch mean lies exactly between two BF16 numbers, the Blackhole packer rounds away from zero. PyTorch takes the neighbour with an even low bit. This can shift both the running mean and every centred input in that channel.

## Solution

The [training fix](../../archive/fixes/batch-mean/tt-metal/05-batch-mean.patch) reduces 1×1 spatial inputs across the batch in FP32, then casts the mean to BF16 with ties to even before centering. Other spatial sizes keep the existing reduction. The [aligned diff](tt-metal/05-batch-mean.patch) has the same implementation and regression with shorter include context so it applies after the [saved variance helper](../save-population-variance/README.md). Related: [TT-Metal #70123](https://github.com/tenstorrent/tt-metal/issues/70123).

## Validation

`test_batch_norm_spatial_singleton_midpoints` in `test_batch_norm_rounding.py` covers both signs and mantissa parities. The [unpatched aligned pin](../../../docs/stack-alignment.md#fix-audit) failed the running-mean check. The [running variance correction](../README.md#batchnorm-and-upgrades) is separate.

On aligned TT-XLA the midpoint, running-variance, aliasing and inference tests passed. [ResNet-18 final BatchNorm](../../../docs/operator-results.md#aligned-singleton-batchnorm) passed output and parameter-gradient checks on two seeds. Six input-gradient positions per seed still failed on both builds; none worsened. The 2×2 control stayed exact between builds.

## Performance

**Reference unmeasured · moderate risk.** The FP32 reduction and explicit rounding need extra storage and cast work on the singleton training path.

On aligned TT-XLA, one cold BF16 2×32×1×1 two-layer training step took 449,935 device cycles against 472,925 before this fix (−4.86%). Tracked peak was unchanged. The failing 512-channel layer was untimed.

## Upstream status

Retire when the native mean rounds midpoints correctly and saved-statistics and training checks pass with equivalent or better gradient agreement.
