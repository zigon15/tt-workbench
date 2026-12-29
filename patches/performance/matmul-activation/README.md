# Matmul activation fusion

**Opt-in · reference TT-MLIR and TT-Metal.** Apply an activation before
writing the matmul result out to memory.

## Problem

A standalone activation reads the full matrix back after matmul. The
compiler can miss the fusion when a cast separates the operations, and
automatic grid selection can drop the requested fused activation.

## Solution

1. [TT-MLIR](tt-mlir/01-linear-relu.patch) folds a single-use ReLU into a
   rank-two linear or matmul. For finite values ReLU can move across
   FP32 → BF16 rounding. The narrowing remains, even if the next use widens.
2. [TT-Metal](tt-metal/01-auto-multicast.patch) attaches ReLU or GELU to
   eligible automatic multicast programs and clears the separate activation
   request to avoid applying it twice.

Unsupported programs and later bias additions keep activation separate:
`ReLU(x + bias)` can differ from `ReLU(x) + bias`. GELU can change rounding.

## Performance

In the [combined level 1 trials](../README.md#activation-and-attention-fusion) with `attention-permute`,
[Tiny MLP 128](../../../docs/optimisations.md#fusion-experiments) lost one
forward ReLU dispatch.

| Tiny MLP 128 | Standard median cycles | Combined | Change |
|---|---:|---:|---:|
| Inference | 18,687 | 17,309 | −7.37% |
| Native training | 90,266 | 88,956 | −1.45% |

Outputs and gradients matched
exactly. Residual CNN 16×16 was unchanged.
The [combined Full run](../../../docs/optimisations.md#full-tt-xla-inference-baseline)
also eliminated the Tiny MLP ReLU dispatch at level 2.

## Validation

[FileCheck](tt-mlir/02-test-linear-relu.patch) covers the
rounding boundary. The [Transformer result](../attention-permute/README.md)
also includes attention fusion.
