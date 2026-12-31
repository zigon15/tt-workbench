# Resolve transpose-convolution weight dtype before slicing

**Standard · TT-NN · aligned TT-XLA and TT-Crank.** Provide the weight type required by circular-buffer sizing.

## Problem

`ConvT2DSliceAttr` stored a weight type separately from the convolution configuration. Input shard selection filled a temporary copy, but `get_L1_usage` read another copy. A missing type could abort validation in `get_cb_info` before the input gradient was produced.

## Solution

The [fix](tt-metal/01-resolve-weight-dtype.patch) records the explicit type or the tensor's dtype in the local L1 and DRAM configurations and both slice constructors. Shard selection and sizing now inherit the same value. There is no fixed dtype or model-specific rule.

## Validation

`test_transpose_weight_dtype.py` covers inferred BF16 and explicit BF16 conversion from FP32, with automatic and height sharding on a 3×3 kernel. All four Blackhole TT-Sim cases passed. The [projection check](../../../docs/operator-results.md#transpose-layout-checks) also includes [shard consistency](../conv-transpose-shard-consistency/README.md).

## Performance

**Timing unmeasured · negligible direct risk.** Resolving a missing field adds no device operation. Correct buffer sizes may change the slice count.

## Limitations

Resolving the dtype alone does not ensure matching weight and output grids.

## Upstream status

Remove when upstream resolves the type before sizing, preserves explicit types and passes the operator and projection gradient checks.
