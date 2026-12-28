# Aligned TT-XLA standard fixes

The [ordered manifest](series.json) pins each patch by SHA-256. Entries
starting with `aligned/` live here. Other entries reuse the reference
files without importing the rest of that series. Numbers preserve original
IDs. Bootstrap applies the listed order per repository on the
[aligned pins](../../../revisions.aligned.lock). TT-Crank is separate.

| Component | Fixes in order |
|---|---|
| TT-XLA | [01 Wheel adapter](../tt-xla/01-batch-norm-wheel/README.md) |
| TT-MLIR | [01 Scatter](../tt-mlir/01-scatter/README.md), [03 Private buffers](../tt-mlir/03-batch-norm/README.md), [04 Saved statistics](tt-mlir/04-save-population-variance/README.md) |
| TT-Metal | [01 Population variance](tt-metal/01-save-population-variance/README.md), [01 Reader sizing](../tt-metal/01-conv-reader/README.md), [04 Pool ties](../tt-metal/04-pool-ties/README.md) |

See [standard verification](../../../docs/optimisations.md#aligned-standard-verification)
and [remaining limitations](../../../docs/stack-alignment.md#aligned-candidate-decisions).
