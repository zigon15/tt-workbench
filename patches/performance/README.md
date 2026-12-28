# Custom performance patches

These [opt-in sets](../README.md#isolated-builds) target the reference stack.
Results are changes in Blackhole TT-Sim device step cycles.

| Set | Purpose | Measured impact |
|---|---|---|
| [compiler-controls](compiler-controls/README.md) | Expose native tuning options | ResNet-18 inference: 36.8% fewer cycles with two options |
| [phase4-controls](phase4-controls/README.md) | Extend convolution and layout search | Unmeasured |
| [matmul-activation](matmul-activation/README.md) | Fuse ReLU or GELU into matmul | Tiny MLP: 7.37% fewer inference cycles, 1.45% fewer training cycles |
| [attention-permute](attention-permute/README.md) | Recognise a combined key permutation | Transformer inference: 33.1% fewer cycles with GELU fusion and corrected precision |
| [p1-nhwc](p1-nhwc/README.md) | Keep channels last | CPU checks only |
| [fp32-reload](fp32-reload/README.md) | Reload convolution partials at full precision | Unmeasured |

## Activation and attention fusion

The [Focus trials](../../benchmarks/campaigns/focus-xla-sdpa.json) paired
`matmul-activation` and `attention-permute` on TT-MLIR `30c73554` and
TT-Metal `3cb68579` against standard level 1, BF16, HiFi4 and FP32 accumulation.
Five compiler FileCheck suites passed. [Host tests](../../tests/test_focus_fusion.py)
cover rounding, permutations, patch order and campaign settings.

## ResNet-18 experiments

| Set | Change to verify |
|---|---|
| `p2-bn-fold` | Fold single-use inference BatchNorm into convolution weights and bias. Prefer native `--conv-multiply-fusion`. |
| `p3-activation-fusion` | Fuse residual adds with activations. Prefer `compiler-controls` with `--eltwise-activation-fusion`. |
| `p4-l1-residency` | Prefer compatible sharded L1 edges across convolutions, adds and ReLUs. Check reshards and payload. |
| `p5-compact-gradients` | Transpose terminal weight-gradient matrices before restoring row-major OIHW. Check padding and gradients. |
| `p6-split-k` | Split wide channel reductions on 1×1 feature maps across four batched products. Check fidelity and core participation. |
