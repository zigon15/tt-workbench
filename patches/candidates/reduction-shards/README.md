# Height reductions across different width shards

In [AlexNet training](../large-filter-gradient/README.md#validation-results)
`8a493567:alexnet--train`, `classifier.5.bias.grad` had relative L2 98.10%
and norm ratio 0.19443. AOT `sum_1` reduces a 1×1000 tensor over a singleton
batch and should preserve every value.

TT-MLIR emitted a 32-core input and single-core output (`%200` → `%201`
in `ttnn_alexnet_g1_1798387280650.mlir`). Dispatch 42267648 wrote locally
on the input grid. The other cores' tiles cannot reach that output shard.

The [TT-NN candidate](tt-metal/01-reduce-height-shards.patch) keeps local
transfers for matching, fully covering grids, widths and orientations.
Otherwise `TensorAccessor` routes input and output separately, potentially
increasing NoC traffic. Tests cover matching, consolidated and reoriented
grids at heights 1 and 33 with a partial tile.

**Performance:** Unmeasured. Device validation is pending.
Compare `filter` and `shards` in the [validation campaign](../../../benchmarks/campaigns/reduction-shards-validation.json).
Check bias values, grids, reader/writer selection, native gradients and timing.
Retire when upstream passes the same cases without the guard.
