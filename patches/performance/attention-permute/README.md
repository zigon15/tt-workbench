# Attention key permutation

[TT-MLIR](tt-mlir/01-sdpa-key.patch) recognises a key permutation combining
head separation and transposition, enabling native scaled dot-product attention
(SDPA). Shape, mask and single-use checks still apply. The reference build
includes [TT-MLIR 04](../../fixes/tt-mlir/04-sdpa-config/README.md) for precision.

**Performance:** [Simple Transformer 32×64 inference](../../../docs/optimisations.md#fused-attention-precision)
fell from 63,111 to 42,215 median cycles (33.1%) vs standard level 1 at
HiFi4/FP32, with 25 → 21 calls. This includes [fused GELU](../matmul-activation/README.md);
the SDPA-only gain is unknown. Native training kept softmax probabilities
for backward and saw no change.
The [combined Full run](../../../docs/optimisations.md#full-tt-xla-inference-baseline)
verified HiFi4/FP32 SDPA on ViT and Transformer at level 2. The Transformer
control lacked complete timing.

**Validation:** [FileCheck](tt-mlir/02-test-sdpa-key.patch) covers the key
permutation. [Focus trials](../README.md#activation-and-attention-fusion)
verified precision in the IR and actual dispatches.
