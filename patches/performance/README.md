# Performance experiments

Use [matched TT-Sim suites](../README.md#isolated-builds).
The first patched build copies sources and build objects to `output/cache/performance/`
using copy-on-write where available. Allow space for a full stack per build.
Suites retain their own patch snapshots.

`compiler-controls` exposes TT-MLIR options through TT-XLA and applies
the same convolution settings during layout validation, weight preparation
and TT-NN execution. Check actual dispatches against a control with overrides
omitted. See [settings](../../docs/optimisations.md#compiler-settings) and
[measured results](../../docs/optimisations.md#workbench-optimisations).

`phase4-controls` extends `compiler-controls` for level 2 convolution and
layout tuning. Select both in that order. The `auto-grid` heuristic ranks
legal layouts and preserves compiler order for ties.

## Activation and attention fusion

Opt-in experiments for the reference stack, TT-MLIR `30c73554` and TT-Metal
`3cb68579`. Use the [matched campaigns](../../benchmarks/README.md#campaigns)
and compare the generated programs and dispatches with the
[unpatched traces](../../docs/optimisations.md#level-1-fusion-and-layout).

- `matmul-activation` passes requested ReLU or GELU to automatically chosen
  dense 2D multicast matmuls. It preserves separate activation if bias is
  added afterwards or the selected program is unsupported. TT-MLIR folds
  single-use linear/matmul → ReLU, including an intervening FP32 → BF16 cast.
  The narrowing remains explicit and protected from merging with a later
  widening. A fused GELU can change rounding; check tensors and gradients.
- `attention-permute` recognises one key permutation combining head separation
  and transposition. It builds the head permutation only after the usual
  shape, mask and single-use checks. Training graphs that retain softmax
  probabilities must remain unfused.
- The `binary` stages additionally enable `compiler-controls`' existing
  elementwise fusion switch. Compare with the `fusion` stages to isolate it.
  The two new patches are tested together; do not attribute a combined timing
  difference to one rewrite without dispatch evidence.

The patches passed five TT-MLIR FileCheck suites on the isolated build.
Host tests cover arithmetic and permutation identities, patch application
and campaign settings. Pair attention fusion with the
[SDPA candidate](../candidates/sdpa-config/README.md) to preserve
[requested precision](../../docs/optimisations.md#fused-attention-precision).
Binary activation fusion [failed a strict gradient check](../../docs/optimisations.md#fusion-experiments).
Keep these sets opt-in.

## ResNet-18 experiments

| Set | Change to verify |
|---|---|
| `p1-nhwc` | Flatten channels-last rows for inference normalisation, ReLU and residual adds; check cancellation of inverse permutations. |
| `p2-bn-fold` | Fold single-use inference BatchNorm into convolution weights and bias. Prefer native `--conv-multiply-fusion`. |
| `p3-activation-fusion` | Fuse residual adds with activations. Prefer `compiler-controls` with `--eltwise-activation-fusion`. |
| `p4-l1-residency` | Prefer compatible sharded L1 edges across convolutions, adds and ReLUs. Check reshards and payload. |
| `p5-compact-gradients` | Transpose terminal weight-gradient matrices before restoring row-major OIHW. Check padding and gradients. |
| `p6-split-k` | Split wide channel reductions on 1×1 feature maps across four batched products. Check fidelity and core participation. |
| `fp32-reload` | Test full-precision partial reloads for bias-free, multi-block Blackhole convolutions. |
