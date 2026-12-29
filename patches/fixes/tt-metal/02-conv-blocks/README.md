# TT-Metal 02 · Convolution reduction block count

**Standard · reference and aligned TT-XLA.** Keep the partial-sum buffer
format consistent with the convolution kernel.

## Problem

Input channel blocks contribute to the same sum. Output channel shards
compute different columns. With two input blocks and four output shards,
each output still has two contributions. Counting eight can make
`get_cb_info` select an incompatible format for intermediate values.

## Solution

The [TT-NN program factory](02-conv-blocks.patch) derives the reduction
count from weight height, which already covers the input channels.
Apply before [reference 03](../03-conv-partials/README.md).
Aligned TT-XLA uses [projection regressions](../../aligned/tt-metal/03-test-projection-gradient/README.md)
and native partial storage.

## Validation

`test_block_sharded_asymmetric_channels` in
`tests/ttnn/unit_tests/operations/conv/test_conv2d_partials.py` checks a
projection weight gradient. In the [aligned audit](../../../../docs/stack-alignment.md#fix-audit)
with [01](../01-conv-reader/README.md), adding 02 corrected 81,920 wrong
values out of 131,072. See [TT-Metal #57353, item 1](https://github.com/tenstorrent/tt-metal/issues/57353).

## Performance

The [aligned 4×4 projection](../../../../docs/optimisations.md#recovered-projection-timing)
matched reader sizing alone at 2,101,372.5 median training cycles with
packing disabled. **Reference and packing-enabled costs unmeasured · moderate
risk.** A different partial format can change L1 use and reload traffic.

## Upstream status

Retire when upstream counts blocks once,
passes the asymmetric case and supports the dependent partial-sum checks.
