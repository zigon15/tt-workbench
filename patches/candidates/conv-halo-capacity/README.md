# Convolution halo capacity

The [TT-MLIR candidate](tt-mlir/01-split-cross-image-halos.patch) targets
the [reference TTNN pipeline](../../../revisions.lock). No optional
dependencies. The [retired filter rewrite](../../archive/candidates/large-filter-gradient/README.md)
is unchanged.

In `ba0caf44:alexnet` the first weight gradient failed compilation before
backward dispatch. Its three independent images use a 55×55 filter with
dilation four (217×217 extent). TT-NN's `untilize_with_halo_program_factory.cpp`
assigns buffer 1 to the halo output. `generate_shard_boundaries` spans the
first through last window per shard, including intervening image boundaries.
The local counters allow 65,535 pages. Native DRAM slicing varies height or
width while retaining the batch.

For flattened outputs 96–127, the original misordered padding
gave 98,528 pages, matching the log. [TT-MLIR 09](../../fixes/tt-mlir/09-conv-padding-order/README.md)
now models the correct padding and gives 98,960
pages. A single image at 32 outputs per shard uses 49,928 pages.

The rewrite checks the span of each minimum tile crossing an image
boundary. If a tile exceeds the page limit and one padded image fits,
it slices NHWC input by batch, reuses the filter and concatenates results
in order. It retains native convolutions and the hardware guard. Scope:
static, unencoded BF16 input and output, BF16 filter, unit stride, no bias
or groups, and at most one tile height of images to bound graph growth.
It leaves oversized individual images and other paths to normal validation.

**Operator verification:** Both `halo_batch.mlir` FileCheck modes passed
on `b6dd78e0` with the patch. Standard TTNN missed both required splits;
the CPU control was unchanged. Cases cover the gradient, 65,535/65,536
boundary, aligned output tiles and oversized images. The [host test](../test_conv_halo.cpp)
verified all five page counts against TT-NN `7abf5547`.

The [Blackhole mock](../conv_halo.mlir) reproduced 98,528 pages before
TT-MLIR 09. The candidate emitted three single-image convolutions
and a concat. The one-image control produced identical IR. All 390 initial
layout evaluations for that convolution exceeded L1. Final validation
selected automatic DRAM height slicing with block height 1024.
The [single-image constraint test](../test_conv_halo_l1.cpp) checked that
configuration with **only** the corrected padding model: peak 1,035,152 B
per core against 1,395,712 B available on the P150 mock, before other live
allocations. The padding-only and standard single-image IR matched.
Compile the test as `TestOpModelLib.cpp` in the [disposable test build](../../fixes/tt-mlir/09-conv-padding-order/README.md#regression-setup).
The page check uses the same host build instructions as the padding check.
Mock feasibility alone cannot establish runtime allocation or gradient correctness.

**Strict failure, attribution inconclusive:** `d6b4373d` → `bce25f39`,
builds `4dd05fa2ba63` → `f6a538b06e2f` before TT-MLIR 09. Reference Performance level 2,
`alexnet_filter` 1×3×224×224, one cold native BF16 step, HiFi4/FP32,
one worker without device timing or NoC. Standard forward passed, then
the 98,528-page error prevented all three gradients. The candidate
matched forward exactly, completed 82 dispatches with zero fallbacks,
and passed bias and input gradients. Weight gradient cosine was 0.032211,
norm ratio 0.493092 and relative L2 error 110.06%. Runtime IR had three
slices, three convolutions, concat and permute. The DRAM-height path
dispatched two convolutions per image. Peak host RSS / reservation was
0.88/30.90 GiB (incomplete) → 0.99/30.97 GiB; candidate tracked peak live
memory was 47,778,048 B. No speed comparison is valid.

**Independent reproducer:** Run [the one-hot test](../test_conv_halo_single.py)
with `TEST_TTNN_HALO=1` on standard Blackhole TT-Sim in the TT-NN Python
environment. The two host cases matched autograd exactly. Both device
input readbacks and the 3×3 control passed. With a 55×55 one-hot filter,
dilation 4 and automatic DRAM height slicing, 6,493/7,744 outputs differed
on both attempts (max absolute error 251). This reproduces a native error
without TT-MLIR, batch splitting or concat. The synthetic input cannot
establish elementwise attribution for the missing layer gradients.

Retire when the backend safely handles these windows directly.
