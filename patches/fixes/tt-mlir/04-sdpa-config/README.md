# TT-MLIR 04 · Fused attention precision

**Standard · reference TT-XLA.** Preserve requested precision when
the compiler fuses scaled dot-product attention (SDPA).

## Problem

The [SDPA runtime](https://github.com/tenstorrent/tt-mlir/pull/5092)
could dispatch HiFi2 without FP32 accumulation even when the graph
requested HiFi4/FP32. This changed the arithmetic as well as the kernel
when comparing separate operations with fused attention.

## Solution

The [fix](04-sdpa-config.patch) carries the compute configuration through
decomposition, op-model validation, code generation and FlatBuffer
serialization. The runtime passes the decoded settings to TT-NN.

## Limitations

Explicit fields win. Unset configurations keep TT-NN defaults; partial
configurations without fidelity use HiFi2. Decode and chunked operations
are separate. Rebuild compiler and runtime together: old readers can ignore
the appended field.

## Validation

`set_compute_kernel_config/sdpa.mlir` covers shared, explicit,
partial and unset settings. [Dispatch tests](../../../../tests/test_sdpa_precision.py)
check the requested precision. In the confirmation all three attention
and 18 other matmul dispatches used HiFi4/FP32.

## Performance

[Focus training](../../../../docs/optimisations.md#sdpa-config-validation)
kept identical gradients and median cycles: MLP 81,897, CNN 198,070 and
Transformer 594,909. None dispatched fused SDPA.

**Isolated inference cost unknown · moderate risk.** Higher precision can
select a different kernel. The 32×64 Transformer screen changed from
34,198 to 34,200 cycles at different precision. The 33.1% saving against
unfused inference includes both attention and GELU fusion.

## Upstream status

Remove once upstream passes validation, serialization and dispatch checks.
