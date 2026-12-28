# Fused attention compute configuration

Reference TT-MLIR `30c73554` with TT-Metal `3cb68579` omitted the SDPA
compute configuration in both op-model queries and the FlatBuffer runtime.
The candidate applies compiler settings to `ttnn.scaled_dot_product_attention`
before decomposition validation and again before analysis. Explicit op fields
win. An unset configuration preserves TT-NN defaults; a partial configuration
without fidelity uses SDPA's HiFi2. Decode and chunked operations are separate.

**Performance:** [Simple Transformer 32×64 inference](../../../docs/optimisations.md#fused-attention-precision)
used 33.1% fewer cycles than standard level 1 with attention and GELU fusion
together at verified HiFi4/FP32. The fix alone has no matched speedup:
the original fused build used HiFi2 without FP32 accumulation.

The [schema change](tt-mlir/01-propagate-sdpa-compute-config.patch)
appends an optional field. Use the matching runtime: an old reader
can silently ignore it. The included FileCheck cases cover global, explicit,
partial and unset settings. See [device evidence](../../../docs/optimisations.md#fused-attention-precision)
and the [Focus comparison](../../../benchmarks/campaigns/focus-xla-sdpa.json).
Remove when upstream validation, serialization and dispatch all agree on the
requested settings. The [retired streaming override](../../archive/precision/sdpa-precision/README.md)
was used only to compare precision settings. The original
[SDPA implementation](https://github.com/tenstorrent/tt-mlir/pull/5092)
introduced the runtime path.
