# TT-Metal 04 · Max-pool ties

**Standard · all builds.** Match PyTorch's max-pool indices. Crank's
inference lowering discards indices, so it cannot verify tie routing.

## Problem

For `[1, 5, 5]`, either maximum gives the same forward value. PyTorch
records index 1, so backward must send the gradient to the first 5.
A parallel reduction could keep the later index instead.

## Solution

The [Blackhole kernel](04-pool-ties.patch) orders register comparisons
so the earlier row-major position wins ties. It compares adjacent rows
before combining pairs and keeps the earlier chunk on an equal maximum.
Related: [TT-Metal #70989](https://github.com/tenstorrent/tt-metal/pull/70989).

## Validation

`test_maxpool_first_maximum` in `test_maxpool_ties.py`
compares both values and indices with PyTorch for 3×3, 5×5 and 7×7
windows. All three failed on the [unpatched aligned pin](../../../../docs/stack-alignment.md#fix-audit).

## Performance

**Reference cost unmeasured · low risk.** The comparison sequence changes
inside the kernel; no extra pooling operation is needed.
On [aligned TT-XLA](../../../../docs/optimisations.md#aligned-cnn-layers),
16×16 ResNet-18 max-pool training took 133,265.5 median device cycles.
The failed control precludes a speed comparison.

## Upstream status

Retire when upstream matches PyTorch's tie
ordering across window sizes and passes the affected backward checks.
