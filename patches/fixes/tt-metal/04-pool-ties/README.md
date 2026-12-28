# TT-Metal 04 · Max-pool ties

Equal maxima could produce the correct value and the wrong index, routing
backward gradients to the wrong input. The [Blackhole kernel change](04-pool-ties.patch)
orders the reduction so the first row-major maximum wins.
Related: [TT-Metal #70989](https://github.com/tenstorrent/tt-metal/pull/70989).

**Regression:** `test_maxpool_first_maximum` in `test_maxpool_ties.py`
compares both values and indices with PyTorch for 3×3, 5×5 and 7×7
windows. All three failed on the [unpatched aligned pin](../../../../docs/stack-alignment.md#fix-audit).

**Performance:** Reference cost unmeasured. On [aligned TT-XLA](../../../../docs/optimisations.md#aligned-cnn-layers),
16×16 ResNet-18 max-pool training took 133,265.5 median device cycles.
The failed control precludes a speed comparison. Retire when upstream matches PyTorch's tie
ordering across window sizes and passes the affected backward checks.
