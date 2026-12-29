# Optional BF16 training forward precision

**Opt-in · reference TT-XLA.** Match the pinned CPU's forward rounding
more closely while preserving native backward.

## Problem

Changing the order of addition can flip a [ReLU mask](../../../docs/optimisations.md#native-backward-diagnostics).
A positive activation passes its upstream gradient, whereas an activation
rounded to zero blocks it. Small forward differences can therefore produce
large gradient errors.

## Solution

The [training callback](tt-xla/01-training-forward.patch) runs after
AOTAutograd separates forward and backward.
For selected BF16 convolutions feeding BatchNorm or ReLU, TT-NN `cumsum`
reproduces the four interleaved FP32 sums and tail of PyTorch's CPU
`gemm_notrans_`. For eight products these sums are `p0+p4`, `p1+p5`,
`p2+p6` and `p3+p7`. Any remainder goes into the first sum before combining
the four in order. BatchNorm centres with the FP32 mean and rounds saved
statistics at the CPU's BF16 boundaries. Residual additions round before ReLU.

## Performance

**Untimed · high risk.** Products and prefix sums can each use 80 MB
before padding. Multiple scans increase traffic and serial work.
The historical comparison below measured numerical agreement only.

## Limitations

Other CPU kernels and oneDNN can differ. The patch handles ungrouped
static convolutions with stride 1 or 2, unit dilation, kernels up to
7×7 and at most 20 million logical products per operation. The BatchNorm path requires
BF16 parameters and buffers, power-of-two sample counts above one and at
most one million activations.

## Validation

[CPU tests](../../../tests/test_training_forward.py)
use a sequential FP32 reference because CPU `cumsum` accumulates in double.
Compare `standard` and `precise` in the [diagnostic campaign](../../../benchmarks/campaigns/training-forward-validation.json).

### Results

With cast preservation, ResNet-18 64×64 training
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

### Host memory

ResNet-18 training peak RSS/reserved GiB was 5.77/30.38 (failed standard),
8.83/16.64 (layout), and 10.44/20.55 (precise). All other peaks were
under 1.01 GiB against 5 reserved. The resource logs recorded swap activity
and pressure on all three stages, including 1,363 and 880 samples respectively
in the precise stage. Another worktree ran training on this host during the
campaign. Treat host timings as incomparable. Keep the full-trace budgets.
