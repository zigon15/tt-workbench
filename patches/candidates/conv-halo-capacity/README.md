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

For flattened outputs 96–127, the [misordered padding](../conv-padding-order/README.md)
gives 98,528 pages, matching the log. Correct padding gives 98,960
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

The [Blackhole mock](../conv_halo.mlir) reproduced 98,528 pages on the
standard compiler. The candidate emitted three single-image convolutions
and a concat. The one-image control produced identical IR. All 390 initial
layout evaluations for that convolution exceeded L1. Final validation
selected automatic DRAM height slicing with block height 1024.
The [single-image constraint test](../test_conv_halo_l1.cpp) checked that
configuration with **only** the corrected padding model: peak 1,035,152 B
per core against 1,395,712 B available on the P150 mock, before other live
allocations. The padding-only and standard single-image IR matched.
Compile the test as `TestOpModelLib.cpp` in the [disposable test build](../README.md#convolution-regressions).
Mock feasibility alone cannot establish runtime allocation or gradient correctness.

Retire when the backend safely handles these windows directly.
