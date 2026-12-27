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
