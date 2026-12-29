# Attention key permutation

**Opt-in · reference and aligned TT-MLIR.** Recognise attention when the graph combines
two changes of key layout into one operation.

## Problem

Fusing scaled dot-product attention (SDPA) avoids writing and reading
the full attention scores between matmul and softmax. The matcher expected
a final transpose of the key. Some graphs put the heads in position
and transpose the key in a single permutation, hiding that pattern.

## Solution

The [matcher](tt-mlir/01-sdpa-key.patch) distinguishes the layout needed
by the original matmul from the one expected by SDPA. Here `B` is batch,
`S` sequence length, `H` heads and `D` features per head.

| Consumer | Key layout starting from `[B,S,H,D]` |
|---|---|
| Separate score matmul | `[B,H,D,S]` |
| Fused SDPA | `[B,H,S,D]` |

The pass validates the proposed key type before rewriting the graph.
Shape, mask and single-use checks still apply. The reference build
includes [TT-MLIR 04](../../fixes/tt-mlir/04-sdpa-config/README.md) for precision.
On aligned TT-XLA the matcher alone dispatched HiFi2 without FP32. The
[precision candidate](../../candidates/sdpa-precision-config/README.md#fused-transformer-inference)
restored HiFi4/FP32 in the Transformer check.

## Performance

[Simple Transformer 32×64 inference](../../../docs/optimisations.md#fused-attention-precision)
fell from 63,111 to 42,215 median cycles (33.1%) vs standard level 1 at
HiFi4/FP32, with 25 → 21 calls. This includes [fused GELU](../matmul-activation/README.md);
the SDPA-only gain is unknown. **Moderate risk:** the replacement changes
kernel selection and can require a separate key permutation. Native
training kept softmax probabilities
for backward and saw no change.
The [combined Full run](../../../docs/optimisations.md#full-tt-xla-inference-baseline)
verified HiFi4/FP32 SDPA on ViT and Transformer at level 2. The Transformer
control lacked complete timing.

## Validation

[FileCheck](tt-mlir/02-test-sdpa-key.patch) covers the key
permutation. [Focus trials](../README.md#activation-and-attention-fusion)
verified precision in the IR and actual dispatches.
