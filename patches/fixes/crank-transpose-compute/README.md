# Match transposed convolution queries to execution

**Standard · TT-MLIR OpModel · aligned TT-XLA and TT-Crank.** Carry the selected
compute kernel configuration through planning.

## Problem

The transposed convolution interface discards the compute configuration.
For BF16 the resulting TT-NN defaults can disable FP32 accumulation and
enable approximate math in the query even when execution uses HiFi4,
FP32 accumulation and precise math.

## Solution

[Forward the configuration](tt-mlir/01-transpose-compute.patch) from
the proposed attributes or the operation to constraint and runtime queries,
including transposed weight and bias preparation. Keep absent settings
unset. Reuse the existing Conv2d attribute resolver for preparation
operations too. The runtime estimate now passes slicing and output padding
to transposed weight preparation, as the constraint query does.
Apply after the [slice fix](../conv-transpose-shard-consistency/README.md).

## Performance

Untimed, unknown risk. Accurate resource estimates can change legal
layouts, peak L1 use and dispatches. Runtime precision defaults are unchanged.

## Validation

`f85c4f53` used approximate math and no FP32 accumulation for the
transposed-convolution query. The [combined check](../../../docs/crank.md#level-2-scatter-and-compiler-queries)
confirms that the query and execution now use the same HiFi4, precise
math and FP32 accumulation. The [trace regression](../../../tests/test_crank_level2.py)
checks all six backward convolution records on each path.

## Limitations

The code is shared by both aligned frontends. Device verification covers
Crank level 2, without bias in the transposed convolution. The trace
exercises constraint queries; standalone runtime estimation and other
compute policies have no separate device measurement.

## Upstream status

Remove when upstream forwards the selected configuration through
constraint queries, runtime estimates and preparation, and the trace
regression confirms agreement with execution.
