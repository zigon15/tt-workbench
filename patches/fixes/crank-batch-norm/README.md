# Training BatchNorm in compiled Crank graphs

**Standard · TT-Crank / TT-MLIR · verified at aligned level 0.** Expose training arithmetic to autograd.

## Problem

Crank implements inference BatchNorm. The compiled ResNet-18 training graph requires a functional training operation with running buffer updates.

## Solution

[Expand functional training BatchNorm](tt-mlir/01-training.patch) before AOTAutograd. Reduce in FP32, round the saved statistics at the parameter dtype and use ATen's BatchNorm backward decomposition. Match CPU centring: channels-last tensors (including 1×1) use the rounded mean for variance, while contiguous spatial tensors use the accumulator. Only running variance receives the sample correction. Inference is unchanged. The standard [scalar fix](../../fixes/crank-scalar-results/README.md) lets AOT write back the batch counter. The preceding [BF16 rounding guard](../bf16-roundtrip/README.md) preserves explicit casts when the saved statistics are consumed in FP32.

## Validation

`test_training_batch_norm.py` checks two updates, activations, running buffers and gradients for singleton and spatial inputs. See the [compiled controls](../../../docs/model-correctness.md#tt-crank-results). The [initial combined layer check](../../../docs/crank.md#compiled-operator-checks) passed spatial output and gradients, but a separate 1×1 test exposed incorrect cancellation. The [host regression](../../../tests/test_crank_batch_norm.py) checks the expression against eager CPU across two updates. With both dependencies, the two direct cases and all 12 layer tensors pass. See [saved statistics](../../../docs/crank.md#batchnorm-saved-statistics) for the device checks and costs. [ResNet-18](../../../docs/crank.md#resnet-18-isolation) still fails gradient quality. The combined revision worsened the weakest cosine. [Local replay](../../../docs/crank.md#local-batchnorm-and-relu-checks) passed all 80 checks, including exact output and parameter gradients at every BatchNorm. The weak bias gradient already receives a different input gradient from the downstream graph.

## Performance

**Untimed · high risk.** Multiple reductions and FP32 intermediates can increase dispatch count and live memory.

## Limitations

Targets `torch.nn.functional.batch_norm` in compiled static NCHW graphs with BF16 or FP32 operands. Eager training is unchanged.

## Upstream status

The aligned pin lacks compiled training BatchNorm. Remove when native Crank passes the counter, running statistics, singleton and spatial gradient checks and the same-input layer comparisons.
