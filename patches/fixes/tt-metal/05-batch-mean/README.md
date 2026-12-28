# TT-Metal 05 · BatchNorm mean rounding

On Blackhole, the BF16 packer rounds midpoints away from zero. The
[training fix](05-batch-mean.patch) reduces 1×1 spatial inputs across
the batch in FP32, then casts the mean to BF16 with ties to even before
centering. Other spatial sizes keep the existing reduction.
Related: [TT-Metal #70123](https://github.com/tenstorrent/tt-metal/issues/70123).

**Regression:** `test_batch_norm_spatial_singleton_midpoints` in
`test_batch_norm_rounding.py` covers both signs and mantissa parities.
The [unpatched aligned pin](../../../../docs/stack-alignment.md#fix-audit)
failed the running-mean check. The [running variance correction](../../README.md#batchnorm-and-upgrades)
is separate.

**Performance:** Extra casts and FP32 storage are unmeasured. Retire when
the native mean rounds midpoints correctly and the affected training checks pass.
