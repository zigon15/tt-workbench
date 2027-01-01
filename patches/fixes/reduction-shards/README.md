# Height reductions across different width shards

**Standard · TT-XLA and TT-Crank.** Route reduced tiles to the cores that own the output, even if the input spans a different grid.

## Problem

In [AlexNet training](../../archive/candidates/large-filter-gradient/README.md#validation-results) `8a493567:alexnet--train`, `classifier.5.bias.grad` had relative L2 98.10% and norm ratio 0.19443. AOT `sum_1` reduces a 1×1000 tensor over a singleton batch and should preserve every value.

TT-MLIR emitted a 32-core input and single-core output (`%200` → `%201` in `ttnn_alexnet_g1_1798387280650.mlir`). Dispatch 42267648 wrote locally on the input grid. The other cores' tiles cannot reach that output shard.

## Solution

The [reference TT-NN fix](../../archive/fixes/reduction-shards/tt-metal/07-reduction-shards.patch) combines two changes. The numbers below identify the stages in the saved regression evidence.

1. **Routing (01).** A 1,000-element vector occupies 32 tiles. When those tiles move from 32 cores to one core, each writer must compute a destination address on that core. When both layouts agree, it can still write locally.
2. **Shape (02).** Squeezing a singleton dimension must preserve the padding of the last tile. Otherwise the runtime mistakes a view for a redistribution.

### Routing

The kernel keeps local transfers for matching, fully covering grids, widths and orientations. Otherwise `TensorAccessor` routes input and output separately, potentially increasing NoC traffic. Tests cover matching, consolidated and reoriented grids at heights 1 and 33 with a partial tile.

The [aligned implementation](tt-metal/07-reduction-shards.patch) also requires L1 residency on both sides and one height slice for local writes. Row-major and split-height paths retain their existing writers.

### Shape

The rank-one view fix keeps the physical width when removing leading singleton dimensions from tiled, width-sharded tensors. `PerformView` passed logical width 1,000 as the padded width instead of 1,024. That looked like a redistribution of 32-wide shards. Actual width changes still go through the original checks.

## Validation

### Operator validation

On Blackhole TT-Sim, the reference TT-Metal build `3cb68579` and a copy with only patch 01 ran the same `test_reduce_height_shards.py` cases. The test compares every BF16 element exactly at heights 1 and 33. The expanded regression keeps all six original cases. Only test coverage changed.

| Destination | Width and shape | Standard | Patch 01 |
|---|---|---|---|
| One core | 1,000, rank one | 968/1,000 wrong at each height | 2/2 passed |
| One core | 1,024 rank one or 1,000 with `keepdim` | 0/4 passed | 4/4 passed |
| 8×4, column-major | Same two controls | 0/4 passed | 4/4 passed |
| 8×4, row-major | Same two controls | 4/4 passed | 4/4 passed |
| 8×4, either orientation | 1,000, rank one | 4 reshape errors | 4 reshape errors |

Patch 01 corrected all ten wrong-value cases (4/18 → 14/18). On reference TT-Metal `b651e026`, patch 01 alone reproduced all four reshape failures. Adding 02 passed **18/18** with the original assertions. In the independent `test_squeeze_tiled_width_shards`, width 119 failed before 02 and passed afterwards; width 128 passed on both. The test verifies exact values, shape, buffer address and shard placement. Four existing tiled and row-major height/width reshape controls also passed with both changes.

The small-grid regression (03) adds nine exact sums. A column-major 2×2 source feeds row-major 2×2, 2×1 and 1×1 destinations at 2×97, 35×119 and 64×128. Standard `b651e026` passed 9/33; the combined fix passed **27 reductions and six reshape checks**. The tests check shard placement after TT-NN materialises the memory configuration. Only tests changed in 03.

### AlexNet output layer

With patch 01 alone, the [isolated classifier](../../../models/README.md#layer-diagnostics) reproduced the original 32-core → one-core sum in `g1` without the layout or large-filter patches. The matched `g2` reduction retained its local writer. `g1` changed from `writer_unary_sharded` to `writer_unary_interleaved_start_id` with the universal reader.

Workbench `eb640f3`, reference TT-XLA Diagnostics level 2, BF16, HiFi4, FP32 accumulation, seed 7, one cold native step, one worker. Identical model and fixture hashes (`aab52709`, `b3b81bf3`), zero fallbacks.

| Suite · build | Bias gradient relative L2 | Bias cosine | Peak / reserved GiB |
|---|---|---|---|
| Standard `78210906` · `6c3c4335` | 123.83% | 0.06844 | 0.91 / 29.87 |
| Patch 01 `05fe6030` · `349b9a69` | 0 | 1 | 0.90 / 30.28 |

The patched run passed all checks. The weight gradient matched exactly on both builds. Output and input-gradient relative L2 stayed at 0.148% and 0.103%. Only the bias gradient changed. The [standard regression](../../../benchmarks/campaigns/reduction-shards-validation.json) uses the isolated classifier with both fixes.

The [combined build](../../../docs/operator-results.md#combined-shard-promotion-evidence) matched the reduction-only classifier on the output, input gradient and both parameter gradients. The [later whole-network check](../../../docs/operator-results.md#sliced-convolution-verification) returned the exact output bias gradient on a local writer. Other gradients failed.

### Aligned operator validation

TT-Metal `868cd359174b` → isolated tree `24ba5d8d2223`, Blackhole TT-Sim v1.10.8, BF16, one pytest process. Both runs used identical tests and changed only `_ttnncpp.so` (standard `ae68409ed630`, rebuilt `be9a74e43697`). The first control lacked writable watcher storage and is **inconclusive**. The valid pair used temporary `generated/` and `build_Release/profiler/` mounts.

| Checks | Control | Fixed |
|---|---:|---:|
| Width shard ownership, heights 1 and 33 | 4/18 | 18/18 |
| Small grids, partial and full tiles | 0/9 | 9/9 |
| Squeeze width 119 and 128 | 1/2 | 2/2 |
| Existing height/width reshape controls | 4/4 | 4/4 |
| Matching DRAM and interleaved split boundary (19 and 20 height tiles) | 3/3 | 3/3 |

The control returned wrong values in 15 cases and rejected nine reshapes. For the 32-core to one-core sum, 968 of 1,000 entries were wrong at both heights. All 36 cases passed with the fix.

### Aligned AlexNet output layer

Snapshot `06425f1523ef`, aligned TT-XLA Diagnostics level 2, Blackhole TT-Sim v1.10.8, `alexnet_classifier` 1×4096, seed 7, BF16, HiFi4/FP32, one worker, one cold native backward step. Model, fixture, CPU reference, compiler pins and profile matched. Only this fix was added (series `6991d083b632`, patch SHA-256 `d383e751ad68…`). No source changes or fallbacks.

| Suite · build | Strict CPU | Bias gradient relative L2 | Bias cosine | Peak host RSS / reserved GiB |
|---|---|---:|---:|---:|
| `f9ab943e` · `b3e18466ae22` | Fail | 123.83% | 0.068442 | 0.92 / 31.58 |
| `a1e09390` · `e7ca2bbd7035` | Pass | 0% | 1 | 0.91 / 31.68 |

`tt-profile compare` found **865 resolved elements**, none new or worse. Only `bias.grad` differed. The output, weight gradient and input gradient were identical across builds (CPU relative L2 0.148%, 0% and 0.103%). Both fixed parameter gradients matched CPU exactly.

In `g1` the control reduced 32 width shards into one. With the fix it retained all 32 shards. Both `g1` and the matching-grid `g2` used `writer_unary_sharded_metal2`. The forced operator cases above verify cross-grid routing independently. This layer does not isolate the cost of either guard or establish whole-model training accuracy.

## Performance

**Cross-grid cost unmeasured · moderate risk.** Routing tiles across cores adds address generation and can increase network traffic. Both original captures recorded 33 calls without device timing. With the full set, the [timed classifier](../../../docs/operator-results.md#shard-fix-device-costs) kept all 32 output shards and used the local writer. Both parameter gradients matched CPU exactly. Native training took 191,223 median step cycles at level 2 versus 176,306 at standard level 1 (+8.46%). Standard level 2 failed accuracy. Neither the cross-grid writer cost nor whole-model accuracy is established. Operator tests have no Workbench RAM reservations.

Aligned classifier training recorded 33 dispatches and 50,890,704 B tracked peak live memory on each build. Timing and NoC were off; the failed control cannot establish a speed comparison.

## Upstream status

Retire when upstream passes the same cases without the fixes. Use the saved snapshot for 01 alone.
