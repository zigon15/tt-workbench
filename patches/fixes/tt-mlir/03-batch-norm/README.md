# TT-MLIR 03 · BatchNorm buffer isolation

**Standard · all builds.** Give each training layer its own saved mean
and variance. Training evidence is from TT-XLA.

## Problem

Two equally wide layers can start with identical vectors of zeros and
ones. Common subexpression elimination lets them share the same values.
TT-NN writes into these buffers in place. After layer B runs, layer A's
backward pass can therefore read B's statistics.

## Solution

The [TTIR to TTNN conversion](03-batch-norm.patch) inserts distinct
`ttnn.assign` copies for shared writable statistics and prevents later
passes from merging the copies again. Single-use buffers
stay unchanged. Related: [TT-MLIR #8561](https://github.com/tenstorrent/tt-mlir/issues/8561).

## Validation

`Dialect/TTIR/batch_norm/batch_norm_training_test.mlir`
checks shared initial values. The [aligned diagnostic](../../../../docs/optimisations.md#aligned-batchnorm)
passed 20/20 checks with this fix and a separate variance correction.

## Performance

**Unmeasured · low risk.** Each shared vector adds storage and a copy
proportional to the channel count. Small layers may be sensitive to
the extra dispatches. The combined diagnostic was untimed.

## Upstream status

Retire when upstream preserves distinct saved statistics through backward.
