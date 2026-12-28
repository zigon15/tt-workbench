# TT-Metal standard fixes

Reference pin `d04395ed8`. See [regression and removal rules](../README.md#reproducing-and-retiring-fixes).

## TT-Metal 01

[Convolution reader sizing](01-conv-reader.patch) includes block headers
and disjoint index segments. Narrow outputs can otherwise overrun the
reader's index buffer. See [#63941](https://github.com/tenstorrent/tt-metal/issues/63941).

**Regression:** `test_conv_discontinuous_reader_indices` covers output
widths 1 and 2. **Performance:** Unmeasured.

## TT-Metal 02

[Reduction block counting](02-conv-blocks.patch) counts each block once
so asymmetric channel sharding selects the correct partial-sum format.
See [#57353, item 1](https://github.com/tenstorrent/tt-metal/issues/57353).

**Regression:** `test_block_sharded_asymmetric_channels` checks a projection
weight gradient. **Performance:** Unmeasured. Required by [03](#tt-metal-03).

## TT-Metal 03

[FP32 convolution partials](03-conv-partials.patch) preserve small residuals
across Blackhole reduction blocks when L1 capacity permits. Apply after
[02](#tt-metal-02). Adapted from [PR #61794](https://github.com/tenstorrent/tt-metal/pull/61794).

**Regression:** `test_two_block_partial_cancellation` and
`test_width_sharded_partial_cancellation` check cancellation across blocks.
**Performance:** Unmeasured; FP32 partials increase storage requirements.

## TT-Metal 04

[Max-pool tie handling](04-pool-ties.patch) selects the first row-major
maximum on Blackhole so backward routes gradients to the same position as
PyTorch. Related: [PR #70989](https://github.com/tenstorrent/tt-metal/pull/70989).

**Regression:** `test_maxpool_first_maximum` covers kernel widths 3, 5 and 7.
**Performance:** Unmeasured.

## TT-Metal 05

[BatchNorm mean rounding](05-batch-mean.patch) rounds BF16 training means
to nearest even on Blackhole for 1×1 spatial inputs.
Related: [#70123](https://github.com/tenstorrent/tt-metal/issues/70123).

**Regression:** `test_batch_norm_spatial_singleton_midpoints` checks ties
between BF16 values. **Performance:** Unmeasured.
