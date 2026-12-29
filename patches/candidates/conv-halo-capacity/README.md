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
predicts 98,528 pages, matching the log. Correct padding predicts 98,960
pages. A single image at 32 outputs per shard predicts 49,928 pages.
These calculations do not establish L1 feasibility.

The rewrite checks the span of each minimum tile crossing an image
boundary. If a tile exceeds the page limit and one padded image fits,
it slices NHWC input by batch, reuses the filter and concatenates results
in order. It retains native convolutions and the hardware guard. Scope:
static, unencoded BF16 input and output, BF16 filter, unit stride, no bias
or groups, and at most one tile height of images to bound graph growth.
It leaves oversized individual images and other paths to normal validation.

**Verification:** The patch includes `halo_batch.mlir` for the gradient,
65,535/65,536 boundary, aligned output tiles, oversized images and CPU
fallback. The [host test](../test_conv_halo.cpp) calls TT-NN's shard
calculations. The [compiler cases](../conv_halo.mlir) isolate one and
three images with the Blackhole mock descriptor. Only `git apply --check`
has passed. Additional slices and dispatches may increase cycles, memory
and compilation time. Strict gradients, fallbacks and costs are unmeasured.
Retire when the backend safely handles these windows directly.
