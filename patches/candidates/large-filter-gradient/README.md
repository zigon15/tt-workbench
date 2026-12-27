# Large filter gradient candidate

This TT-MLIR candidate targets the first AlexNet weight gradient on
Blackhole. In [the combined layout run](../layout-safety/README.md#validation)
`82a1aaeb:alexnet--train`, native backward failed before the first backward
dispatch. Buffer 1 needed 98,528 pages. TT-Metal checks the 65,535-page
limit because its local circular buffer counters are 16-bit.

## Lowering

With the [locked revisions](../../../revisions.lock), PyTorch/XLA's
`BuildConvBackwardWeight` emits a convolution with the upstream gradient
as its filter. TT-XLA passes it through. In `ttir_alexnet_g1_1798372958421.mlir`,
`%77` uses a 55×55 filter with dilation 4, so each output covers a 217×217
window. TT-MLIR's `OperationValidationAndFallback` varies the activation
block height and tries L1, DRAM width and DRAM height configurations.
TT-NN slices spatial work; the filter's dilation and extent remain.
The original validation reported no legal fallback.

The [candidate](tt-mlir/01-large-filter-gradient.patch) runs before TT-MLIR's
generic channel-last conversion. For the exact ungrouped, bias-free BF16
HWNC operation it pads the input, collects the original 11×11 RGB windows in
two sets of three slices, and contracts `[64, 3025] × [3025, 363]` on device.
The original autograd graph still requests native input, bias and weight
gradients. The input-gradient convolution is unchanged. Extra copies,
temporary storage and a different accumulation order are possible.

## Validation and retirement

From a clean checkout with the [simulator stack](../../../docs/reference.md#blackhole-simulator-and-tt-xla):

```sh
uv run tt-profile campaign validate benchmarks/campaigns/large-filter-validation.json
uv run tt-profile campaign run benchmarks/campaigns/large-filter-validation.json --background
```

Compare the standard build, the two earlier candidates, and that pair
plus this change. Each stage runs ResNet-18 before AlexNet. Check both
model and fixture hashes, first-layer IR, dispatch timing, strict BF16
agreement, gradient quality, fallbacks and peak RAM. The CPU test checks
indexing against `unfold` and the contraction against convolution autograd
in double precision. The MLIR test checks the rewrite, an alternative
padding case and CPU fallback isolation.

Keep this candidate opt-in until the affected native training and control
cases pass. Retire it once the pinned stack supports this geometry within
the hardware limit and passes matched device checks without the rewrite.

## Validation results

Campaign `04a2a544` used one worker, seed 7, BF16, HiFi4, FP32 accumulation,
one cold step with NoC and 16,000 profiler programs for training. Both
FileCheck modes passed on the isolated compiler. The CPU fallback control
also passed on the standard compiler, which failed the TTNN rewrite check.
Model and fixture hashes matched across stable captures.

| Build | ResNet-18 inference / training | AlexNet inference / training |
|---|---|---|
| Standard `fcc5b9dca287` | Pass / grid validation failure | Both failed with floating-point exceptions |
| Layout pair `c80bfd14286d` | Pass / mismatch | Pass / 98,528-page failure |
| Pair + filter `49b7420683b7` | Pass / mismatch | Pass / mismatch |

In the last two stages, ResNet-18 inference took 431,513 cycles (128/128
timed), AlexNet inference 823,322 (46/46). ResNet-18 training had the same
parameter cosine 0.89458 and norm ratio 0.98901 on both builds. The new
AlexNet backward IR includes the expected 64×3025 by 3025×363 matmul.
The first layer dispatched one matmul, two concatenations and seven slices.
All 16 parameter gradients returned, but aggregate cosine was 0.81678 and
norm ratio 0.81737. First-layer weight and input gradient relative L2 were
22.04% and 22.07%. The worst tensor `classifier.5.bias.grad` (98.10%)
comes from summing a 1×1000 tensor across the singleton batch. The input
was width-sharded on 32 cores and the result on one. Investigate this
independently of convolution.

The completed runs recorded no XLA fallbacks. Both completed ResNet-18
backward passes timed 1,726/1,727 dispatches and AlexNet timed 337/338;
all logged dropped markers. No training speedup is established. Peak
RSS/reservation in GiB, in stage order:

| Workload | Standard | Layout pair | Pair + filter |
|---|---:|---:|---:|
| ResNet-18 inference | 4.05 / 5 | 4.04 / 5 | 3.96 / 5 |
| ResNet-18 training | 14.75 / 25.68 | 27.16 / 27.90 | 26.76 / 30.62 |
| AlexNet inference | 1.43 / 9 | 5.05 / 9 | 5.03 / 9 |
| AlexNet training | 1.71 / 25.68 | 6.92 / 27.90 | 26.33 / 30.62 |

Failed runs give partial memory measurements. Keep training exclusive.
