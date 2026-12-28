# TT-Metal 02 · Convolution reduction block count

The [TT-NN program factory fix](02-conv-blocks.patch) counts reduction blocks
from weight height. Multiplying again by the number of output channel shards
made `get_cb_info` choose the wrong partial-sum format for asymmetric block
sharding. Apply before [03](../03-conv-partials/README.md).

**Regression:** `test_block_sharded_asymmetric_channels` in
`tests/ttnn/unit_tests/operations/conv/test_conv2d_partials.py` checks a
projection weight gradient. In the [aligned audit](../../../../docs/stack-alignment.md#fix-audit)
with [01](../01-conv-reader/README.md), adding 02 corrected 81,920 wrong
values out of 131,072. See [TT-Metal #57353, item 1](https://github.com/tenstorrent/tt-metal/issues/57353).

**Performance:** Unmeasured. Retire when upstream counts blocks once,
passes the asymmetric case and supports the dependent partial-sum checks.
