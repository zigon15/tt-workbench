# Preserve compiled scalar result shapes

**Standard · TT-Crank / TT-MLIR · aligned level 0.** Restore scalar shape for AOT writeback.

## Problem

In `1cb83490:resnet18_batchnorm`, Crank lifted a scalar constant as
`[1]`. Adding it to the scalar batch counter returned a one-element
vector. AOT's `copy_` then failed because the destination had rank zero.

## Solution

[Restore rank zero](tt-mlir/01-scalar.patch) at the compiled output
boundary only when FX expects a scalar and the lowered output is `[1]`.
Keep one-element vectors and the runtime shape check intact.

## Validation

`test_scalar_results.py` compares scalar mutation and a one-element vector.
The [BatchNorm regression](../../candidates/crank-batch-norm/README.md) checks two updates.
The [isolated layer](../../../docs/crank.md#compiled-operator-checks) went
from a shape exception to passing all outputs and gradients.

## Performance

**Untimed · low risk.** A shape-only conversion may add a reshape.

## Limitations

This addresses output rank. Integer width and non-scalar broadcasting
remain subject to the backend's existing support.

## Upstream status

The aligned pin exposes a vector for the updated scalar. Remove when
upstream preserves both counter and vector ranks in compiled graphs.
