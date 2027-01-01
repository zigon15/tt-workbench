# Custom performance patches

For TT-Crank see [Crank performance candidates](../candidates/README.md#crank-performance-candidates).

These [opt-in sets](../README.md#isolated-builds) were originally measured on earlier revisions. Check [current frontend eligibility](../README.md#frontend-compatibility) before use. Results are changes in Blackhole TT-Sim device step cycles. See the [retired experiments](../archive/README.md) for superseded or unsuccessful trials. The [Full inference comparison](../../docs/optimisations.md#full-tt-xla-inference-baseline) measured all six together at level 2: six faster, one unchanged, one inconclusive. All passed strict CPU checks. Individual contributions remain unresolved.

| Set | Purpose | Measured impact |
|---|---|---|
| [compiler-controls](compiler-controls/README.md) | Expose native tuning options | ResNet-18 inference: 36.8% fewer cycles with two options |
| [phase4-controls](phase4-controls/README.md) | Extend convolution and layout search | Combined only |
| [matmul-activation](matmul-activation/README.md) | Fuse ReLU or GELU into matmul | Combined Tiny MLP trial: 7.37% fewer inference cycles, 1.45% fewer training cycles |
| [attention-permute](attention-permute/README.md) | Recognise a combined key permutation | Transformer inference: 33.1% fewer cycles with GELU fusion and corrected precision |
| [p1-nhwc](p1-nhwc/README.md) | Keep channels last | Combined only |
| [fp32-reload](fp32-reload/README.md) | Reload convolution partials at full precision | Unavailable: requires the old partial-sum fix |

## Activation and attention fusion

The [Focus trials](../../benchmarks/campaigns/focus-xla-sdpa.json) paired `matmul-activation` and `attention-permute` on TT-MLIR `30c73554` and TT-Metal `3cb68579` against standard level 1, BF16, HiFi4 and FP32 accumulation. Five compiler FileCheck suites passed. [Host tests](../../tests/test_focus_fusion.py) cover rounding, permutations, patch order and campaign settings.
