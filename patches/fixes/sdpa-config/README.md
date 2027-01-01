# Fused attention precision

**Standard · TT-XLA and TT-Crank.** Preserve requested precision when the compiler fuses scaled dot-product attention (SDPA).

## Problem

The [SDPA runtime](https://github.com/tenstorrent/tt-mlir/pull/5092) could dispatch HiFi2 without FP32 accumulation even when the graph requested HiFi4/FP32. This changed the arithmetic as well as the kernel when comparing separate operations with fused attention.

## Solution

The [reference](../../archive/fixes/sdpa-config/tt-mlir/04-sdpa-config.patch) and [aligned](tt-mlir/04-sdpa-config.patch) diffs set SDPA options before decomposition validates the kernel. They carry the compute configuration through decomposition, op-model validation, code generation and FlatBuffer serialization. The runtime passes the decoded settings to TT-NN. The aligned diff uses the native matmul guard as context and needs no [FP32 convolution change](../../archive/candidates/aligned-conv-fp32/README.md).

## Limitations

Explicit fields win. Unset configurations keep TT-NN defaults; partial configurations without fidelity use HiFi2. Decode and chunked operations are separate. Rebuild compiler and runtime together: old readers can ignore the appended field. Device evidence covers TT-XLA fused inference only. No training graph in these checks dispatched SDPA.

## Validation

`set_compute_kernel_config/sdpa.mlir` covers shared, explicit, partial and unset settings. [Dispatch tests](../../../tests/test_sdpa_precision.py) check the requested precision. In the reference confirmation all three attention and 18 other matmul dispatches used HiFi4/FP32.

### Aligned compiler

On `ed855b9814c7` the general pass omitted both requested HiFi4/FP32 and explicit HiFi3; the SDPA-only option was unknown. The isolated fix (tree `f3c6c8a0afb5`) built `ttmlir-opt`, `ttmlir-translate` and `TTMLIRRuntime`. All three `sdpa.mlir` FileCheck commands passed, including explicit HiFi3/FP32-off, partial HiFi2 and unset settings. Conv2d multiple-option, unset-packer and large-K matmul controls passed.

The Blackhole mock passed decomposition, padding workaround and both level 1 fusion files (`sdpa.mlir`, `sdpa_in_models.mlir`). Use normal dispatch and a writable working directory: a slow-dispatch grid mismatch (12×10 vs 11×10) and blocked watcher output made earlier checks **inconclusive**. Both causal and masked calls in the upstream EmitC `transformer/scaled_dot_product_attention.mlir` fixture retained HiFi4 and FP32 in TTNN IR, generated C++ and the decoded size-prefixed FlatBuffer with decomposition disabled.

### Fused Transformer inference

Experiment snapshot `06425f1523ef`, aligned TT-XLA Performance level 1, Blackhole TT-Sim v1.10.8, Simple Transformer 32×64, BF16, seed 7, one cold step and one worker. Both builds used [attention-permute](../../performance/attention-permute/README.md) to trigger fusion and requested HiFi4/FP32.

| Suite · build | TTNN config | Fused dispatch | Strict CPU relative L2 |
|---|---|---|---:|
| `3ebac659` · `bcdf2e46a845` | Missing | HiFi2, FP32 off | Pass · 0.435% |
| `073d948f` · `fd10fce9546b` | HiFi4/FP32 | HiFi4/FP32 | Pass · 0.434% |

Only this fix changed (series `0ed279cc9ec5`). All six other matrix dispatches retained HiFi4/FP32. Maximum absolute error stayed at 0.03125. `tt-profile compare` found no new or worsened elementwise failures. Model, fixture, CPU hashes, profile and matcher bytes matched. Neither run recorded fallbacks or source changes.

## Performance

The aligned pair recorded 40 dispatches, 270,336 B tracked peak live memory and 0.76/4 GiB peak host RSS each. Timing and NoC were off. The precision mismatch excludes the control from performance rankings.

[Reference Focus training](../../../docs/focus-results.md#sdpa-config-validation) kept identical gradients and median cycles: MLP 81,897, CNN 198,070 and Transformer 594,909. None dispatched fused SDPA.

**Isolated inference cost unknown · moderate risk.** Higher precision can select a different kernel. The 32×64 Transformer screen changed from 34,198 to 34,200 cycles at different precision. The 33.1% saving against unfused inference includes both attention and GELU fusion.

## Upstream status

Remove once upstream passes validation, serialization and dispatch checks.
