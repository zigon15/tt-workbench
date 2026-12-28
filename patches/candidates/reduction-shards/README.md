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

## Operator validation

On Blackhole TT-Sim, the reference TT-Metal build `3cb68579` and a copy
with only this candidate ran the same `test_reduce_height_shards.py` cases.
The test compares every BF16 element exactly at heights 1 and 33. The
expanded regression keeps all six original cases. Only test coverage changed.

| Destination | Width and shape | Standard | Candidate |
|---|---|---|---|
| One core | 1,000, rank one | 968/1,000 wrong at each height | 2/2 passed |
| One core | 1,024 rank one or 1,000 with `keepdim` | 0/4 passed | 4/4 passed |
| 8×4, column-major | Same two controls | 0/4 passed | 4/4 passed |
| 8×4, row-major | Same two controls | 4/4 passed | 4/4 passed |
| 8×4, either orientation | 1,000, rank one | 4 reshape errors | 4 reshape errors |

The guard corrected all ten wrong-value cases (4/18 → 14/18 passing).
For a 32-wide output shard, `adjust_shape` requests `[1000]` from padded
`[1,1,32,1024]`. `tensor_ops.cpp` rejects that width change. Keeping the
dimension or using a full tile removes this separate failure. The four
original failing assertions remain enabled.

**Performance:** Unmeasured. Operator tests have no device timing or
Workbench memory reservations. The [AlexNet comparison](../../../benchmarks/campaigns/reduction-shards-validation.json)
is unverified. Keep opt-in pending the reshape cases and native gradient checks.
Retire when upstream passes the same cases without the guard.
