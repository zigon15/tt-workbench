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

## AlexNet output layer

The [isolated classifier](../../../models/README.md#layer-diagnostics)
reproduced the original 32-core → one-core sum in `g1` without the layout
or large-filter patches. The matched `g2` reduction retained its local
writer. `g1` changed from `writer_unary_sharded` to
`writer_unary_interleaved_start_id` with the universal reader.

Workbench `eb640f3`, reference TT-XLA Diagnostics level 2, BF16, HiFi4,
FP32 accumulation, seed 7, one cold native step, one worker. Identical
model and fixture hashes (`aab52709`, `b3b81bf3`), zero fallbacks.

| Suite · build | Bias gradient relative L2 | Bias cosine | Peak / reserved GiB |
|---|---|---|---|
| Standard `78210906` · `6c3c4335` | 123.83% | 0.06844 | 0.91 / 29.87 |
| Only `reduction-shards` `05fe6030` · `349b9a69` | 0 | 1 | 0.90 / 30.28 |

The patched run passed all checks. The weight gradient matched exactly
on both builds. Output and input-gradient relative L2 stayed at 0.148%
and 0.103%. Only the bias gradient changed. Reuse `configuration.json`
from suite `2026-12-28_07-31-03Z_classifier-layout-control_78210906`
with `--candidate reduction-shards` for the patched comparison.

**Performance:** Both captures recorded 33 calls without device timing.
Operator tests have no Workbench memory reservations. No speedup or
whole-model gradient result is established. Keep opt-in while the four
reshape cases fail. Retire when upstream passes the same cases without
the guard.
