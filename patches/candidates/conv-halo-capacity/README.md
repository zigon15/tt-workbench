# Convolution halo capacity

**Candidate · [reference TT-MLIR](../../../revisions.lock) · blocked by a
weight-gradient failure.** The rewrite restores execution. Strict numerical
attribution is inconclusive. No optional dependencies.

## Problem

A convolution core needs input rows beyond the output region it owns.
TT-NN gathers this overlap (the halo) in a local buffer. A tile that
straddles two images can require a contiguous span covering most of both
images, even though the images are independent.

In `ba0caf44:alexnet` the first weight gradient failed compilation before
backward dispatch. Its three independent images use a 55×55 filter with
dilation four (217×217 extent). TT-NN's `untilize_with_halo_program_factory.cpp`
assigns buffer 1 to the halo output. `generate_shard_boundaries` spans the
first through last window per shard, including intervening image boundaries.
The local counters allow 65,535 pages. Native DRAM slicing varies height or
width while retaining the batch.

For flattened outputs 96–127, the first 11×11 image ends at position 120.

| Geometry | Pages required | Limit 65,535 |
|---|---:|---|
| Original query with misordered padding | 98,528 | Exceeded |
| [Corrected query](../../fixes/tt-mlir/09-conv-padding-order/README.md) | 98,960 | Exceeded |
| One image, 32 outputs per shard | 49,928 | Fits |

## Solution

The [rewrite](tt-mlir/01-split-cross-image-halos.patch) checks the span of each minimum tile crossing an image
boundary. If a tile exceeds the page limit and one padded image fits,
it slices NHWC input by batch, reuses the filter and concatenates results
in order. It retains native convolutions and the hardware guard.

```text
Batch → image slices → independent convolutions with one shared filter → concatenate
```

## Limitations

Requires static, unencoded BF16 input and output, BF16 filter, unit stride, no bias
or groups, and at most one tile height of images to bound graph growth.
It leaves oversized individual images and other paths to normal validation.

The [retired filter rewrite](../../archive/candidates/large-filter-gradient/README.md)
used fixed tensor dimensions. This candidate uses window geometry and capacity.

## Performance

**Untimed · high risk.** Separate images can add launches, copies and
temporary outputs. DRAM height slicing dispatched two convolutions per
image. The layer completed 82 dispatches with zero fallbacks and tracked
peak live memory of 47,778,048 B. The control stopped before backward.

| Capture | Peak host RSS / reserved GiB | Timing comparison |
|---|---:|---|
| `d6b4373d` control | 0.88 / 30.90 (partial) | Compilation failed |
| `bce25f39` candidate | 0.99 / 30.97 | Strict gradient failure |

## Validation

### Operator and memory constraints

Both `halo_batch.mlir` FileCheck modes passed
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

### Native layer gradients

`d6b4373d` → `bce25f39`,
builds `4dd05fa2ba63` → `f6a538b06e2f` before TT-MLIR 09. Reference Performance level 2,
`alexnet_filter` 1×3×224×224, one cold native BF16 step, HiFi4/FP32,
one worker without device timing or NoC. Standard forward passed, then
the 98,528-page error prevented all three gradients. The candidate
matched forward exactly and passed bias and input gradients.
Weight gradient cosine was 0.032211,
norm ratio 0.493092 and relative L2 error 110.06%. Runtime IR had three
slices, three convolutions, concat and permute.

### Independent reproducer

Run [the one-hot test](../test_conv_halo_single.py)
with `TEST_TTNN_HALO=1` on standard Blackhole TT-Sim in the TT-NN Python
environment. The two host cases matched autograd exactly. Both device
input readbacks and the 3×3 control passed. With a 55×55 one-hot filter,
dilation 4 and automatic DRAM height slicing, 6,493/7,744 outputs differed
on both attempts (max absolute error 251). This reproduces a native error
without TT-MLIR, batch splitting or concat. The synthetic input cannot
establish elementwise attribution for the missing layer gradients.

The separate [sliced weight packing candidate](../conv-sliced-weight-packing/README.md)
addresses the disagreement between TT-NN's weight and activation blocks
observed in both height slices of `bce25f39`. Layer attribution remains
inconclusive.

## Upstream status

Retire when the backend safely handles these windows directly.
