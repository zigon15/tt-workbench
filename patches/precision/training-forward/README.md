# Optional BF16 training forward precision

This [TT-XLA patch](tt-xla/01-training-forward.patch) targets
[ReLU mask differences](../../../docs/optimisations.md#native-backward-diagnostics).
It changes the AOT training forward callback while preserving native backward.
For selected BF16 convolutions feeding BatchNorm or ReLU, TT-NN `cumsum`
reproduces the four interleaved FP32 sums and tail of PyTorch's CPU
`gemm_notrans_`. It also computes BatchNorm statistics in FP32 with explicit
BF16 boundaries and rounds residual additions before ReLU.

## Limits and verification

Other CPU kernels and oneDNN can differ. The patch handles ungrouped
static convolutions with stride 1 or 2, unit dilation, kernels up to
7×7 and at most 20 million logical products per operation. Products and
prefix sums can each use 80 MB before padding. The BatchNorm path requires
BF16 parameters and buffers, power-of-two sample counts above one and at
most one million activations. [CPU tests](../../../tests/test_training_forward.py)
use a sequential FP32 reference because CPU `cumsum` accumulates in double.
Compare `standard` and `precise` in the [diagnostic campaign](../../../benchmarks/campaigns/training-forward-validation.json).

## Results

**Performance:** Untimed. With cast preservation, ResNet-18 64×64 training
parameter cosine rose from 0.89458 to 0.999892. Nine tensors still failed
strict checks. See [historical selections](../../README.md#saved-selections).

Campaign `1be19d7b` included the [cast guard](../../fixes/tt-mlir/06-bf16-roundtrip/README.md)
in `training-forward`. Its stages used one worker with adaptive admission at
80%, one BF16 step, seed 7 and no timing or detailed NoC capture. The model
and fixture hashes matched, no XLA fallbacks were recorded and the four
standard backward cases failed before returning gradients. All three builds
passed the ResNet-18 inference control. The layout pair `c80bfd14286d`
passed residual CNN training only. Adding the combined set produced build
`5e43e85d8936` with 20 FP32 `ttnn.cumsum` operations for ResNet-18 and
`AccumulationDeviceOperation` dispatches. The new cast regression and the
existing TTIR and TTNN typecast folding tests passed on this build.

| Native training | Input relative L2, layout → precise | Precise parameter cosine / norm ratio | Strict checks |
|---|---:|---:|---|
| ResNet-18 64×64 | 49.04% → 1.74% | 0.999892 / 1.000857 | 9 parameter tensors failed |
| Tiny CNN 8×8 | 4.28% → 0.17% | 0.999999 / 0.999659 | Pass |
| Encoder-decoder 32×32 | 2.22% → 0.75% | 0.999987 / 0.999698 | Pass |
| Residual CNN 16×16 | 0.24% → 0.24% | 0.999993 / 0.999688 | Pass |

All 17 ResNet-18 ReLU outputs matched exactly. Relative L2 passed for
every gradient; elementwise failures remained in the stem BatchNorm
parameters, stem convolution and six convolution weights in layers 1–2.
The largest absolute error was 2.75 in `conv1.weight.grad`. The training
rating passed but the overall numerical comparison still failed.

ResNet-18 training peak RSS/reserved GiB was 5.77/30.38 (failed standard),
8.83/16.64 (layout), and 10.44/20.55 (precise). All other peaks were
under 1.01 GiB against 5 reserved. The resource logs recorded swap activity
and pressure on all three stages, including 1,363 and 880 samples respectively
in the precise stage. Another worktree ran training on this host during the
campaign. Treat host timings as incomparable. Keep the full-trace budgets.
