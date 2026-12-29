# Aligned TT-XLA standard fixes

The [ordered manifest](series.json) pins each patch by SHA-256. Entries
starting with `aligned/` live here. Other entries reuse the reference
files without importing the rest of that series. Numbers preserve original
IDs. Bootstrap applies the listed order per repository on the
[aligned pins](../../../revisions.aligned.lock). TT-Crank is separate.

| Component | Fixes in application order |
|---|---|
| TT-XLA | [01 Wheel adapter](../tt-xla/01-batch-norm-wheel/README.md) |
| [TT-MLIR](tt-mlir/README.md) | Scatter, private buffers, saved statistics |
| [TT-Metal](tt-metal/README.md) | Population variance, reader sizing, pool ties, block counting, projection tests, mean rounding |

The projection test adds no runtime code. The aligned series leaves
FP32 packing selection and partial storage at their native settings.

See [standard verification](../../../docs/optimisations.md#aligned-standard-verification)
and [remaining limitations](../../../docs/stack-alignment.md#aligned-candidate-decisions).
