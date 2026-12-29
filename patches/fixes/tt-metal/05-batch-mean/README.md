# TT-Metal 05 · BatchNorm mean rounding

**Standard · reference TT-XLA.** The [aligned version](../../aligned/tt-metal/05-batch-mean/README.md)
has separate validation.

## Problem

At 1×1 each channel has one value per image. When the batch mean lies
exactly between two BF16 numbers, the Blackhole packer rounds away from
zero. PyTorch takes the neighbour with an even low bit. This can shift
both the running mean and every centred input in that channel.

## Solution

The [training fix](05-batch-mean.patch) reduces 1×1 spatial inputs across
the batch in FP32, then casts the mean to BF16 with ties to even before
centering. Other spatial sizes keep the existing reduction.
Related: [TT-Metal #70123](https://github.com/tenstorrent/tt-metal/issues/70123).

## Validation

`test_batch_norm_spatial_singleton_midpoints` in
`test_batch_norm_rounding.py` covers both signs and mantissa parities.
The [unpatched aligned pin](../../../../docs/stack-alignment.md#fix-audit)
failed the running-mean check. The [running variance correction](../../README.md#batchnorm-and-upgrades)
is separate.

## Performance

**Unmeasured · moderate risk.** The FP32 reduction and explicit rounding
need extra storage and cast work on the singleton training path.

## Upstream status

Retire when
the native mean rounds midpoints correctly and the affected training checks pass.
