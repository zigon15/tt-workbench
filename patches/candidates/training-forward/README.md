# BF16 training forward candidate

In [ReLU diagnostics](../../../docs/optimisations.md#native-backward-diagnostics)
`75d9a73b`, one changed activation mask accounted for almost all of the
Tiny CNN gradient error at the ReLU. The final ResNet-18 ReLU showed a
similar jump. All observed gates agreed with their own forward outputs.

## What changes

On the [pinned stack](../../../revisions.lock), TT-XLA passes HiFi4 and
FP32 destination settings to TT-MLIR. Blackhole's matrix engine still
aligns products in groups of eight before accumulating (`mvmul` in
`ttsim/src/tensix.cpp`). TT-NN has an ordered FP32 SFPU scan in `cumsum`,
with direct unpack to the destination for FP32 data and the accumulator.
The PJRT precision flags do not select that implementation for convolution.

- [TT-XLA](tt-xla/01-training-forward.patch) changes only the AOT training
  forward callback. It packs windows of selected ungrouped BF16 convolutions
  feeding BatchNorm or ReLU. The reduction follows the four interleaved
  FP32 sums, tail and final additions in the pinned PyTorch CPU
  `BlasKernel.cpp` `gemm_notrans_`. It also computes training BatchNorm
  statistics in FP32 with explicit BF16 boundaries and rounds residual
  adds before ReLU. AOTAutograd still generates native backward.
- [TT-MLIR](tt-mlir/01-preserve-bf16-roundtrip.patch) keeps the rounding
  in FP32 → BF16 → FP32. `ttir.typecast` has a conservative folding
  attribute, but StableHLO conversion uses the default and `ttnn.typecast`
  has no such attribute. The candidate guards both canonicalizers. Its
  FileCheck failed on both dialects on the standard compiler; the lossless
  widening control folded as expected.

## Limits and verification

This is a diagnostic correctness candidate. The reduction order is specific
to the CPU kernel used here; other hosts and oneDNN can differ. It applies
to static convolutions with stride 1 or 2, unit dilation, kernels up to
7×7 and at most 20 million logical products per operation. Products and
prefix sums can each use 80 MB before padding. The BatchNorm path requires
BF16 parameters and buffers, power-of-two sample counts above one and at
most one million activations. The cast guard also affects other graphs
in this isolated build. Check compiler IR, memory and runtime before any
broader use.

From a clean checkout with the [simulator stack](../../../docs/reference.md#blackhole-simulator-and-tt-xla):

```sh
uv run tt-profile campaign validate benchmarks/campaigns/training-forward-validation.json
uv run tt-profile campaign run benchmarks/campaigns/training-forward-validation.json --background
uv run tt-profile analyse RUN_ID --probes
```

The [CPU tests](../../../tests/test_training_forward.py) use a sequential
FP32 reference for the TT-NN scan because CPU `cumsum` uses double
accumulation. Separate exact integer tests exercise the actual graph
expression. The campaign checks the standard build, the layout candidates
and the additional precision changes with the same fixtures and strict
limits. Require unprobed confirmation before promotion. Retire this set
once the native stack passes the same gradient checks without the rewrite.

## Results

Campaign `1be19d7b` used one worker per stage with adaptive admission at
80%, one BF16 step, seed 7 and no timing or detailed NoC capture. The model
and fixture hashes matched, no XLA fallbacks were recorded and the four
standard backward cases failed before returning gradients. All three builds
passed the ResNet-18 inference control. The layout pair `c80bfd14286d`
passed residual CNN training only. Adding `training-forward` produced build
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
