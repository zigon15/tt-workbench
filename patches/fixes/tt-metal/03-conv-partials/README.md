# TT-Metal 03 · FP32 convolution partial sums

Even with FP32 destinations, a two-block reduction can round the first
partial to BF16 before the final reload. The [Blackhole fix](03-conv-partials.patch)
preserves FP32 spills and configures the reload when the buffers fit in L1.
Requires [02](../02-conv-blocks/README.md). The spill path excludes 1D
depthwise convolution. Adapted from [TT-Metal #61794](https://github.com/tenstorrent/tt-metal/pull/61794).

**Regression:** `test_two_block_partial_cancellation` and
`test_width_sharded_partial_cancellation` in `test_conv2d_partials.py`
expose lost residuals. The [aligned port](../../../../docs/stack-alignment.md#fix-audit)
passed all three cancellation cases after 01 and 02 alone failed them.

**Performance:** Unmeasured. FP32 partials consume more L1. Retire when
upstream passes cancellation, asymmetric and depthwise checks within the
same memory constraints.
