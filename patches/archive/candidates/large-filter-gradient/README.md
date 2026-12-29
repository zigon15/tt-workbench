# Archived large filter gradient

**Archived · reference TT-MLIR.** A fixed-shape contraction bypassed the
page limit. The model still failed strict gradient checks.

## Problem

This TT-MLIR candidate targets the first AlexNet weight gradient on
Blackhole. In [the combined layout run](../../../fixes/layout-safety.md#validation)
`82a1aaeb:alexnet--train`, native backward failed before the first backward
dispatch. Buffer 1 needed 98,528 pages. TT-Metal checks the 65,535-page
limit because its local circular buffer counters are 16-bit.

### Lowering

With the [locked revisions](../../../../revisions.lock), PyTorch/XLA's
`BuildConvBackwardWeight` emits a convolution with the upstream gradient
as its filter. TT-XLA passes it through. In `ttir_alexnet_g1_1798372958421.mlir`,
`%77` uses a 55×55 filter with dilation 4, so each output covers a 217×217
window. TT-MLIR's `OperationValidationAndFallback` varies the activation
block height and tries L1, DRAM width and DRAM height configurations.
TT-NN slices spatial work; the filter's dilation and extent remain.
The original validation reported no legal fallback.

## Solution

The [archived rewrite](tt-mlir/01-large-filter-gradient.patch) runs before TT-MLIR's
generic channel-last conversion. For the exact ungrouped, bias-free BF16
HWNC operation it pads the input, collects the original 11×11 RGB windows in
two sets of three slices, and contracts `[64, 3025] × [3025, 363]` on device.
The original autograd graph still requests native input, bias and weight
gradients. The input-gradient convolution is unchanged. Extra copies,
temporary storage and a different accumulation order are possible.

## Retirement decision

**Retired for shape specificity; accuracy inconclusive.** The archived patch
matches the bytes from `8a493567` (`f3386818592f`). It requires exact
224×224×3×1, 64×1×55×55 and 11×11×3×64 types and literal contraction
sizes, without checking device capacity. The CPU indexing test and both
FileCheck modes passed again on the current reference pins in isolation.
These checks cannot qualify a shape-specific compiler rule. The failed control
has no backward tensors to attribute the model errors.

[TT-MLIR 10](../../../fixes/tt-mlir/10-conv-halo-capacity/README.md)
and [TT-Metal 08](../../../fixes/tt-metal/08-conv-sliced-weight-packing/README.md)
now address the tested geometry on reference TT-XLA. Revisit contraction
only with generic capacity checks and validated native gradients.

## Validation

The [CPU test](../../../../tests/test_large_filter_gradient.py) checks `unfold`
indexing and convolution autograd in double precision. FileCheck covers
the rewrite, alternate padding and CPU fallback isolation. The
[standard reproducer](../../../../benchmarks/campaigns/large-filter-validation.json)
retains only the control. For historical replay, use the snapshot in
`8a493567` with its recorded base, residual guard and layout fixes.
No upstream issue is known for this reproducer.

### Validation results

Campaign `04a2a544` used one worker, seed 7, BF16, HiFi4, FP32 accumulation,
one cold step with NoC and 16,000 profiler programs for training. Both
FileCheck modes passed on the isolated compiler. The CPU fallback control
also passed on the standard compiler, which failed the TTNN rewrite check.
The same TTNN check failed with just the residual and layout guards and
passed after adding this rewrite. Model and fixture hashes matched across
stable captures.

| Build | ResNet-18 inference / training | AlexNet inference / training |
|---|---|---|
| Standard `fcc5b9dca287` | Pass / grid validation failure | Both failed with floating-point exceptions |
| Layout pair `c80bfd14286d` | Pass / mismatch | Pass / 98,528-page failure |
| Pair + filter `49b7420683b7` | Pass / mismatch | Pass / mismatch |

ResNet-18 training had the same
parameter cosine 0.89458 and norm ratio 0.98901 on both builds. The new
AlexNet backward IR includes the expected 64×3025 by 3025×363 matmul.
The first layer dispatched one matmul, two concatenations and seven slices.
All 16 parameter gradients returned, but aggregate cosine was 0.81678 and
norm ratio 0.81737. First-layer weight and input gradient relative L2 were
22.04% and 22.07%. The worst tensor `classifier.5.bias.grad` (98.10%)
comes from a [singleton batch reduction](../../../fixes/tt-metal/07-reduction-shards/README.md).
The standard build now includes that separate correction.

## Performance

Inference was unchanged between the layout pair and the pair plus filter:
ResNet-18 took 431,513 cycles (128/128 timed) and AlexNet 823,322 (46/46).
The completed runs recorded no XLA fallbacks. Both completed ResNet-18
backward passes timed 1,726/1,727 dispatches and AlexNet timed 337/338;
all logged dropped markers. **Training cost inconclusive · high risk.**
Collecting windows requires extra slices, joins and temporary storage.

### Peak host RSS / reservation (GiB)

| Workload | Standard | Layout pair | Pair + filter |
|---|---:|---:|---:|
| ResNet-18 inference | 4.05 / 5 | 4.04 / 5 | 3.96 / 5 |
| ResNet-18 training | 14.75 / 25.68 | 27.16 / 27.90 | 26.76 / 30.62 |
| AlexNet inference | 1.43 / 9 | 5.05 / 9 | 5.03 / 9 |
| AlexNet training | 1.71 / 25.68 | 6.92 / 27.90 | 26.33 / 30.62 |

Failed runs give partial memory measurements. Keep training exclusive.
