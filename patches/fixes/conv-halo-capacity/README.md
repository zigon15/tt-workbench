# Convolution halo capacity

**Standard · TT-MLIR · both TT-XLA stacks and TT-Crank.** Split a batch when one output tile spans too many input pages. The verified DRAM path requires [TT-Metal 08](../conv-sliced-weight-packing/README.md) for correct weight packing.

## Problem

A convolution core needs input rows beyond the output region it owns. TT-NN gathers this overlap (the halo) in a local buffer. A tile that straddles two images can require a contiguous span covering most of both images, even though the images are independent.

In `ba0caf44:alexnet` the first weight gradient failed compilation before backward dispatch. Its three independent images use a 55×55 filter with dilation four (217×217 extent). TT-NN's `untilize_with_halo_program_factory.cpp` assigns buffer 1 to the halo output. `generate_shard_boundaries` spans the first through last window per shard, including intervening image boundaries. The local counters allow 65,535 pages. Native DRAM slicing varies height or width while retaining the batch.

For flattened outputs 96–127, the first 11×11 image ends at position 120.

| Geometry | Pages required | Limit 65,535 |
|---|---:|---|
| Original query with misordered padding | 98,528 | Exceeded |
| [Corrected query](../conv-padding-order/README.md) | 98,960 | Exceeded |
| One image, 32 outputs per shard | 49,928 | Fits |

## Solution

The [rewrite](tt-mlir/10-conv-halo-capacity.patch) checks the span of each minimum tile crossing an image boundary. If a tile exceeds the page limit and one padded image fits, it slices NHWC input by batch, reuses the filter and concatenates results in order. It retains native convolutions and the hardware guard.

```text
Batch → image slices → independent convolutions with one shared filter → concatenate
```

## Limitations

Requires static, unencoded BF16 input and output, BF16 filter, unit stride, no bias or groups, and at most one tile height of images to bound graph growth. It leaves oversized individual images and other paths to normal validation.

The [retired filter rewrite](../../archive/candidates/large-filter-gradient/README.md) used fixed tensor dimensions. This fix uses window geometry and capacity.

## Performance

On [aligned TT-XLA](../../../docs/operator-results.md#aligned-input-filters) the split AlexNet layer used 77 calls versus 49 with packing alone at the same tracked peak. Native slicing already worked for that filter with corrected packing. Aligned cycle cost remains unknown.

**Combined cost only · high risk.** Splitting images adds launches, copies and temporary outputs. With sliced weight packing, one cold `alexnet_filter` training step took **7,141,228 device span cycles**. The [standard control](#native-layer-gradients) stopped before backward. There is no valid speed comparison or isolated cost for either fix.

| Capture | Peak host RSS / reserved GiB | Timing comparison |
|---|---:|---|
| `d6b4373d` control | 0.88 / 30.90 (partial) | Compilation failed |
| `bce25f39` halo only | 0.99 / 30.97 | Strict gradient failure |
| `15e4defb` halo + sliced weight packing | 0.84 / 7.02 | Passed, untimed |
| `dc6cf370` same pair, device timing | 3.41 / 10.71 | Passed, 82/82 calls timed |

`dc6cf370` used reference TT-XLA Performance level 2, BF16, HiFi4/FP32, native backward, 1×3×224×224, seed 7, one worker and no NoC.

| Phase | Span cycles | Summed dispatch cycles | Calls | Kernels |
|---|---:|---:|---:|---:|
| Forward | 63,450 | 51,947 | 11 | 26 |
| Backward | 7,076,597 | 6,991,209 | 71 | 160 |
| Whole step including gaps | 7,141,228 | 7,043,156 | 82 | 186 |

Backward included seven convolutions (5,842,558 summed cycles), six padded slices (751,173) and one concatenation (231). The convolution total includes the input gradient. These are measured operation costs; the overhead of splitting cannot be isolated from this trace.

## Validation

### Aligned backend

ResNet-18 224×224 required 103,040 pages for the first filter gradient. Its 49 output positions per image permit a 32-position tile to cross an image boundary. One padded 229×229 image fits in 52,441 pages. Both FileCheck modes passed. The [isolated gradients](../../../docs/operator-results.md#aligned-input-filters) matched unpatched level 0 exactly, including 700 strict weight errors. The full network completed backward with [poor direction](../../../docs/model-correctness.md#resnet-18-resolution-checks).

### Operator and memory constraints

Both `halo_batch.mlir` FileCheck modes passed on `b6dd78e0` with the patch. Standard TTNN missed both required splits; the CPU control was unchanged. Cases cover the gradient, 65,535/65,536 boundary, aligned output tiles and oversized images. The [host test](tt-mlir/tests/test_conv_halo.cpp) verified all five page counts against TT-NN `7abf5547`.

The [Blackhole mock](tt-mlir/tests/conv_halo.mlir) reproduced 98,528 pages before TT-MLIR 09. The candidate emitted three single-image convolutions and a concat. The one-image control produced identical IR. All 390 initial layout evaluations for that convolution exceeded L1. Final validation selected automatic DRAM height slicing with block height 1024. The [single-image constraint test](tt-mlir/tests/test_conv_halo_l1.cpp) checked that configuration with **only** the corrected padding model: peak 1,035,152 B per core against 1,395,712 B available on the P150 mock, before other live allocations. The padding-only and standard single-image IR matched. Compile the test as `TestOpModelLib.cpp` in the [disposable test build](../conv-padding-order/README.md#regression-setup). The page check uses the same host build instructions as the padding check. Mock feasibility alone cannot establish runtime allocation or gradient correctness.

### Native layer gradients

`d6b4373d` → `bce25f39`, builds `4dd05fa2ba63` → `f6a538b06e2f` before TT-MLIR 09. Reference Performance level 2, `alexnet_filter` 1×3×224×224, one cold native BF16 step, HiFi4/FP32, one worker without device timing or NoC. Standard forward passed, then the 98,528-page error prevented all three gradients. The candidate matched forward exactly and passed bias and input gradients. Weight gradient cosine was 0.032211, norm ratio 0.493092 and relative L2 error 110.06%. Runtime IR had three slices, three convolutions, concat and permute.

### Independent reproducer

Run [the one-hot test](../conv-sliced-weight-packing/tt-metal/tests/test_conv_halo_single.py) with `TEST_TTNN_HALO=1` on Blackhole TT-Sim in the TT-NN Python environment. On TT-Metal `7abf5547` before 08, the two host cases matched autograd exactly. Both device input readbacks and the 3×3 control passed. With a 55×55 one-hot filter, dilation 4 and automatic DRAM height slicing, 6,493/7,744 outputs differed on both attempts (max absolute error 251). This reproduces a native error without TT-MLIR, batch splitting or concat. The synthetic input cannot establish elementwise attribution for the missing layer gradients.

### Combined layer verification

`15e4defb` (Workbench `4e5319f`, build `28bbaa8f8c4a`) passed forward and all three strict CPU gradient checks with both candidates. The model, fixture, CPU reference, settings and backward runtime IR matched `bce25f39`. The newer stack also includes TT-MLIR 09 and TT-XLA 02. All six gradient convolutions used 24,640 packed rows instead of 96,800.

`tt-profile compare` found identical forward, input-gradient and bias-gradient tensors. All 22,910 weight-gradient values previously outside CPU tolerance passed, with no new failures. Weight-gradient relative L2 error was 0.139%, cosine 0.999999 and norm ratio 0.999667. Both captures recorded 82 dispatches, zero fallbacks and 47,778,048 B tracked peak live memory. The standard control lacks gradients, so the layer pass applies to the pair.

The [timed confirmation](#performance) matched all four tensors in `15e4defb` exactly, with the same fixture, CPU reference and ordered patch hashes. It retained the same dispatch count, zero fallbacks and tracked peak live bytes. TTNN emitted three slices and a concatenation. The six filter-gradient convolution dispatches used 14-tile blocks; all eight applicable operations used HiFi4 and FP32 accumulation.

### Full AlexNet backward

The [whole-model check](../../../docs/operator-results.md#sliced-convolution-verification) `5284537d` returned all 17 gradients. Strict CPU checks failed on 15. The backward TTIR shows why the split cannot feed the other gradients:

```text
ReLU backward %104 ┬─ transposed convolution %107 → input gradient
                   ├─ permute %109 → convolution %110 → weight gradient
                   └─ sum %112 → bias gradient
```

Only the middle branch splits. The three 55×55 weight preparations were the only DRAM-sliced preparations in the runtime IR. The six resulting convolutions used 24,640 packed rows. Concatenation `%210` feeds only the output permutation and readback of `features.0.weight.grad`. The independent contraction in `8a493567` reproduced the large CPU discrepancy on that gradient, while the input and bias gradients matched between implementations exactly. The incoming `%104` itself was not saved. The strict isolated test supplies a fixed incoming gradient and passes.

## Upstream status

Retire when the backend safely handles these windows directly.
