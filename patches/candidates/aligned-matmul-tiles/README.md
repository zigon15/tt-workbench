# Empty matmul tile counts on the aligned backend

**Candidate · TT-NN · aligned TT-XLA, TT-Metal `0d4ee36de69c`.**
Keep invalid layouts from crashing matmul program selection.

## Problem

AlexNet inference at levels 1 and 2 terminates during compilation with
SIGFPE. Its three classifier products have one output row. A speculative
row-major operand with height 1 gives zero complete 32-row tiles.
`create_simple_matmul_program_config` clamps the per-core row count to
zero, then divides by it. The same risk applies to output columns.
The [control traceback](../../../docs/model-correctness.md#aligned-tt-xla-execution-failures)
does not identify the native instruction.

## Solution

The [pin](fixes.json) selects the [reference TT-NN patch](../../fixes/matmul-tiles/tt-metal/06-matmul-tiles.patch)
unchanged. Reject zero M or N tile counts before computing block counts.
Valid tiled inputs keep the same selection logic. Independent of the
[readback candidate](../aligned-sharded-readback/README.md).

## Validation

The embedded `test_matmul_rejects_incomplete_output_tiles` checks both
axes and valid tiled controls. [Model checks](../../../benchmarks/campaigns/aligned-layout-recovery.json)
cover both failing levels (`4288398c`, `42f8f88b`) and Tiny MLP training.
Both direct controls crashed with SIGFPE. All operator and AlexNet inference
checks passed on [the combined build](../../../docs/optimisations.md#aligned-layout-recovery).
Tiny MLP returned identical tensors with unchanged calls and tracked peak.
The [reference evidence](../../fixes/matmul-tiles/README.md#validation)
uses a different backend revision.

## Performance

**Untimed · negligible risk.** Two host checks on valid products. No
additional device work or memory allocation in the guard.

## Limitations

Direct callers must supply a valid tiled product. This guard does not
address convolution backward or other causes of arithmetic exceptions.
