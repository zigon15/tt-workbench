# TT-MLIR 04 · Fused attention precision

The [SDPA fix](04-sdpa-config.patch) (formerly `sdpa-config`) propagates
compute configuration through decomposition, op-model validation, code
generation, FlatBuffers and runtime dispatch. Previously the [SDPA runtime](https://github.com/tenstorrent/tt-mlir/pull/5092)
silently used HiFi2 without FP32 accumulation for a HiFi4/FP32 request.

Explicit fields win. Unset configurations keep TT-NN defaults; partial
configurations without fidelity use HiFi2. Decode and chunked operations
are separate. Rebuild compiler and runtime together: old readers can ignore
the appended field.

**Regression:** `set_compute_kernel_config/sdpa.mlir` covers shared, explicit,
partial and unset settings. [Dispatch tests](../../../../tests/test_sdpa_precision.py)
check the requested precision. Remove once upstream passes the validation,
serialization and dispatch checks.

**Performance:** [Isolated validation](../../../../docs/optimisations.md#sdpa-config-validation)
found identical Focus training cycles and gradients. The inference control
used lower precision. The 33.1% Transformer saving includes attention and
GELU fusion, which remain opt-in.
