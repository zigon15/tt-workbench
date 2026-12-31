# Match transpose-convolution preparation to execution

**Standard · TT-NN and TT-MLIR · aligned TT-XLA and TT-Crank.** Keep weight packing compatible with the operation that consumes the weights.

## Problem

Halo expansion turns a stride-two transposed convolution into a stride-one micro-op. For a 1×1 kernel, preparation can mistakenly treat that micro-op as a matmul and reuse the input grid. Execution sees the original stride and can select fewer output cores. The [projection reproducer](../../../docs/operator-results.md#resnet-18-projection) showed 16 weight blocks for eight output blocks. The compiler's internal preparation query also discarded the requested slicing policy.

## Solution

The [TT-NN change](tt-metal/01-use-original-matmul-eligibility.patch) checks matmul eligibility on the original geometry before sharing the ordinary packing code. Weight and bias preparation retain the expanded geometry for buffer sizing. The [TT-MLIR query](tt-mlir/01-query-transpose-slice.patch) passes the selected slice configuration. The existing block-count checks remain active. Use [dtype propagation](../conv-transpose-weight-dtype/README.md) when the weight type is implicit.

## Validation

`test_transpose_shard_consistency.py` uses one-hot weights, unequal channel counts, zero and nonzero output padding, explicit height sharding and a stride-one control. The [fixture correction](tt-metal/02-test-dram-config.patch) places configuration tensors in DRAM as in the captured graph. All four Blackhole TT-Sim cases passed exactly. See [combined layer results](../../../docs/operator-results.md#transpose-layout-checks).

## Performance

**Timing unmeasured · moderate risk.** The grid and padded weight width can change L1 use, core count and transfers. The two changes add no new kernel.

## Limitations

The layer check measures both projection fixes together. It cannot establish the independent effect of either one. The projection has no bias or explicit slice count. Bias preparation still assumes zero output padding because its public API lacks that argument.

## Upstream status

Remove when the upstream preparation query preserves slicing and the runtime uses compatible grids across the operator and projection checks.
