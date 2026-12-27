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
