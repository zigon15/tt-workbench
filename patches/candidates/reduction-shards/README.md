# Height reductions across different width shards

The [large filter validation](../large-filter-gradient/README.md#validation-results)
exposed a bias-gradient error in AlexNet. In `8a493567:alexnet--train`,
`classifier.5.bias.grad` had relative L2 98.10% and norm ratio 0.19443.
The saved AOT backward (`sum_1`) reduces the 1×1000 output gradient over
the singleton batch, so all 1,000 values should be preserved.

## Why the layout matters

TT-XLA emits a StableHLO reduction. TT-MLIR accepts a width-sharded input
on 32 cores and a single-core width-sharded output (`%200` → `%201` in
`ttnn_alexnet_g1_1798387280650.mlir`). Dispatch 42267648 used the local
sharded reader and writer for this pair. TT-NN builds the output spec
from the requested grid, but the local height reduction runs on the
input grid and writes to local buffers. It cannot move the other cores'
tiles into the single output shard. The two 4096-wide bias reductions
had matching input and output grids.

The [TT-NN candidate](tt-metal/01-reduce-height-shards.patch) applies
the same ownership checks already used for the opposite reduction axis.
It keeps local transfers for identical, fully covering shard grids,
widths and orientations. Otherwise the existing `TensorAccessor` kernels
route the input and output separately. This may add NoC traffic. It
does not change the reduction, user model, autograd or numerical limits.

## Reproduce and verify

Use the [pinned Blackhole stack](../../../docs/reference.md#blackhole-simulator-and-tt-xla)
from a clean checkout. The candidate includes TT-NN checks for matching,
consolidated and reoriented grids at heights 1 and 33 with a partial tile.

```sh
uv run tt-profile campaign validate benchmarks/campaigns/reduction-shards-validation.json
uv run tt-profile campaign run benchmarks/campaigns/reduction-shards-validation.json --background
```

The three builds reuse the same [preset](../../../benchmarks/presets/large-filter-workloads.json)
with device timing and no detailed NoC capture. This tests the missing
timing coverage without increasing the profiler buffer again. Compare
within this campaign. Verify the final bias tensor, emitted shard specs,
reader and writer choices, all native gradients, fallbacks and peak RAM.
Retire the candidate when the upstream height reduction handles different
shards correctly and the affected tests pass without it.
