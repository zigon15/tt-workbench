# Extended convolution and layout controls

Select [compiler-controls](../compiler-controls/README.md) first. At level 2
the [TT-MLIR convolution controls](tt-mlir/01-conv-parameters.patch) expose
block sizes, buffering, reader splitting and halo placement. [Layout search](tt-mlir/02-layout-search.patch)
adds a beam width and `auto-grid` ranking by estimated tile work and reshard
cost. Ties preserve compiler order. [TT-Metal](tt-metal/01-guard-width-divisor.patch)
guards the width divisor.

**Performance:** The [combined Full run](../../../docs/optimisations.md#full-tt-xla-inference-baseline)
requested `auto-grid`. Its isolated cost is unknown.
[Host tests](../../../tests/test_compiler_search.py)
cover routing. Automatic grid scoring requires [BF16 and explicit HiFi4](../../../docs/optimisations.md#workbench-overrides).
