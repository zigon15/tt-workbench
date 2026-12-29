# Route height reductions to the correct width shards

**Candidate · TT-Metal `868cd359174b` · aligned TT-XLA.** Preserve tile
ownership and physical padding during TT-NN height reduction.

## Problem

The local writer borrows L1 buffers on input cores. When a reduction
consolidates 32 width shards onto one core, each input core cannot simply
write its own local output. A separate rank-one view can drop the padded
width when the last tile is partial.

## Solution

The [port](tt-metal/01-reduce-height-ownership.patch) retains the aligned
L1 check. The local path requires tiled, unsplit height reduction, matching
width-sharded grids, orientations and shard widths, and full tile coverage.
Other tiled reductions use independent source and destination accessors.
Row-major and split-height paths retain their existing writers. Squeezing
leading singleton dimensions preserves the physical width of a tiled,
width-sharded vector, as in the [reference fix](../../fixes/tt-metal/07-reduction-shards/README.md).

## Validation

The embedded `test_reduce_height_shards.py` and `test_reshape.py` preserve
the reference checks and add matching DRAM shards plus interleaved sums
at 19 and 20 height tiles, either side of the split threshold.
[Host checks](../../../tests/test_backend_ports.py) verify the retained
regressions and independent application on both backend source trees.

### Blackhole TT-Sim operators

Aligned TT-Metal `868cd359174b`, isolated tree `24ba5d8d2223`,
TT-Sim v1.10.8, BF16, one pytest process. Both runs used identical tests
and changed only `_ttnncpp.so` (standard `ae68409ed630`, rebuilt
`be9a74e43697`). The first control lacked writable watcher storage and
is **inconclusive**. The valid pair used temporary `generated/` and
`build_Release/profiler/` mounts.

| Checks | Standard | Candidate |
|---|---:|---:|
| Width shard ownership, heights 1 and 33 | 4/18 | 18/18 |
| Small grids, partial and full tiles | 0/9 | 9/9 |
| Squeeze width 119 and 128 | 1/2 | 2/2 |
| Existing height/width reshape controls | 4/4 | 4/4 |
| Matching DRAM and interleaved split boundary | 3/3 | 3/3 |

The control returned wrong values in 15 cases and rejected nine reshapes.
For the 32-core to one-core sum, 968 of 1,000 entries were wrong at
both heights. All 36 cases passed with the port. Operator checks have no
Workbench RAM reservation or device timing.

### AlexNet output layer

Snapshot `06425f1523ef`, aligned TT-XLA Diagnostics level 2, Blackhole
TT-Sim v1.10.8, `alexnet_classifier` 1×4096, seed 7, BF16, HiFi4/FP32,
one worker, one cold native backward step. Model, fixture, CPU reference,
compiler pins and profile matched. Only this set was selected (series
`6991d083b632`, patch SHA-256 `d383e751ad68…`). No source changes or fallbacks.

| Suite · build | Strict CPU | Bias gradient relative L2 | Bias cosine | Peak host RSS / reserved GiB |
|---|---|---:|---:|---:|
| `f9ab943e` · `b3e18466ae22` | Fail | 123.83% | 0.068442 | 0.92 / 31.58 |
| `a1e09390` · `e7ca2bbd7035` | Pass | 0% | 1 | 0.91 / 31.68 |

`tt-profile compare` found **865 resolved elements**, none new or worse.
The direct comparison differs on `bias.grad` because the control is wrong.
The output, weight gradient and input gradient were identical across builds
(CPU relative L2 0.148%, 0% and 0.103%). Both candidate parameter gradients
matched CPU exactly.

In `g1` the standard compiler reduced 32 width shards into one. With
the port it retained all 32 shards. Both `g1` and the matching-grid
`g2` used `writer_unary_sharded_metal2`. The forced operator cases above
verify cross-grid routing independently.

## Performance

The classifier recorded 33 dispatches and 50,890,704 B tracked peak live
memory on each build. Device timing and NoC were off. The failed control
cannot establish a speed comparison.

**Cross-grid cost unmeasured · moderate risk.** Accessor routing can add address generation,
NoC traffic and local buffering. Matching L1 grids keep the local writer.
The reshape change preserves the allocation for eligible views.

## Limitations

The layer comparison covers the whole set. It does not isolate the cost of
either guard or establish whole-model training accuracy.
