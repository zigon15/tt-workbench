# Performance experiments

Use [matched TT-Sim suites](../../docs/profile-capture.md#test-optional-patches).
The first patched build copies sources and build objects to `output/cache/performance/`
using copy-on-write where available. Allow space for a full stack per build.
Suites retain their own patch snapshots.

`compiler-controls` exposes TT-MLIR options through TT-XLA and applies
the same convolution settings during layout validation, weight preparation
and TT-NN execution. Check actual dispatches against a control with overrides
omitted. See [settings](../../docs/reference.md#compiler-settings) and
[measured results](../../docs/optimisations.md#workbench-optimisations).

`phase4-controls` extends `compiler-controls` for level 2 convolution and
layout tuning. Select both in that order. The `auto-grid` heuristic ranks
legal layouts and preserves compiler order for ties.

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
