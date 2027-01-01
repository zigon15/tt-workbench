# Convolution reduction block count

**Standard · all builds.** Keep the partial-sum buffer format consistent with the convolution kernel.

## Problem

Input channel blocks contribute to the same sum. Output channel shards compute different columns. With two input blocks and four output shards, each output still has two contributions. Counting eight can make `get_cb_info` select an incompatible format for intermediate values.

## Solution

The [TT-NN program factory](tt-metal/02-conv-blocks.patch) derives the reduction count from weight height, which already covers the input channels. Apply before [FP32 partials](../../archive/fixes/conv-fp32/README.md). Both aligned builds include the [projection regression](tt-metal/03-test-projection-gradient.patch) and native partial storage.

## Validation

`test_block_sharded_asymmetric_channels` in `tests/ttnn/unit_tests/operations/conv/test_conv2d_partials.py` checks a projection weight gradient. In the [aligned audit](../../../docs/stack-alignment.md#fix-audit) with [01](../conv-reader/README.md), adding 02 corrected 81,920 wrong values out of 131,072. See [TT-Metal #57353, item 1](https://github.com/tenstorrent/tt-metal/issues/57353).

With only reader sizing, both channel configurations failed with L1 packing enabled. Adding the block count fix passed all four [forward and gradient checks](../../../docs/operator-results.md#packed-projection-gradients). For the control, apply only the test patch on top of reader sizing. With packing disabled, all compared projection and block tensors were unchanged.

## Performance

The [aligned 4×4 projection](../../../docs/operator-results.md#recovered-projection-timing) matched reader sizing alone at 2,101,372.5 median training cycles with packing disabled. **Reference and packing-enabled costs unmeasured · moderate risk.** A different partial format can change L1 use and reload traffic.

## Upstream status

Retire when upstream counts blocks once, passes the asymmetric case, both packing modes and the dependent partial-sum checks.
