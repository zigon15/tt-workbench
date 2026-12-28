# Matmul activation fusion

[TT-MLIR](tt-mlir/01-linear-relu.patch) folds single-use ReLU into linear
or matmul while preserving FP32 → BF16 rounding. [TT-Metal](tt-metal/01-auto-multicast.patch)
attaches ReLU or GELU to eligible automatic multicast programs. Unsupported
programs and later bias additions keep activation separate. GELU can change rounding.

**Performance:** In the [combined level 1 trials](../README.md#activation-and-attention-fusion),
[Tiny MLP 128](../../../docs/optimisations.md#fusion-experiments) lost one
forward ReLU dispatch. Inference fell 18,687 → 17,309 median cycles (7.37%)
and native training 90,266 → 88,956 (1.45%). Outputs and gradients matched
exactly. Residual CNN 16×16 was unchanged.
The [combined Full run](../../../docs/optimisations.md#full-tt-xla-inference-baseline)
also eliminated the Tiny MLP ReLU dispatch at level 2.

**Validation:** [FileCheck](tt-mlir/02-test-linear-relu.patch) covers the
rounding boundary. The [Transformer result](../attention-permute/README.md)
also includes attention fusion.
