# Fused attention compute configuration

On the reference stack, TT-MLIR omitted the SDPA compute configuration in
both op-model queries and the FlatBuffer runtime. The candidate passes the
existing compiler settings through ordinary `ttnn.scaled_dot_product_attention`
before decomposition validation and again before analysis. Explicit op fields
win. An unset configuration preserves TT-NN defaults; a partial configuration
without fidelity uses SDPA's HiFi2. Decode and chunked operations are separate.

The schema appends an optional field. Use the matching runtime: an old reader
can silently ignore it. The included FileCheck cases cover global, explicit,
partial and unset settings. See [device evidence](../../../docs/optimisations.md#fusion-experiments)
and the [Focus comparison](../../../benchmarks/campaigns/focus-xla-sdpa.json).
Remove when upstream validation, serialization and dispatch all agree on the
requested settings. The optional streaming trials require a separate
[precision patch](../../precision/README.md).
