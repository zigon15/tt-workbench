# TT-Metal 03 · FP32 convolution partial sums

**Standard · reference TT-XLA on Blackhole.** Requires
[correct reduction block counts](../02-conv-blocks/README.md).

## Problem

When convolution runs in blocks, the kernel can write a partial sum to
local memory (L1) and reload it for the last block. FP32 destination
registers alone cannot protect a value rounded during that write.

The cancellation test uses three exactly representable BF16 inputs:

| Stage | BF16 intermediate | FP32 intermediate |
|---|---:|---:|
| Compute 256 + 1 | 257 | 257 |
| Store and reload | 256 | 257 |
| Subtract 256 | **0** | **1** |

## Solution

The [program factory](03-conv-partials.patch) checks whether the larger
buffers fit. It can select FP32 storage even when the packer does not
accumulate in L1, then configures the kernel to reload the stored format.
The final output can still be BF16. The program cache key includes the
storage format so an invocation with less free L1 can use a different
program safely.

## Performance

**Unmeasured · moderate risk.** A stored FP32 partial needs twice the
bytes per element of BF16. That leaves less L1 for other buffers and
increases local traffic on a spill and reload. The effect on step cycles
depends on how often the convolution uses this path.

## Validation

`test_two_block_partial_cancellation` and
`test_width_sharded_partial_cancellation` in `test_conv2d_partials.py`
expose lost residuals. The [aligned port](../../../../docs/stack-alignment.md#fix-audit)
passed all three cancellation cases after 01 and 02 alone failed them.

## Limitations

The spill path excludes 1D depthwise convolution. If the extra buffer
cannot fit, the original rounding risk remains. The separate
[optional reload change](../../../performance/fp32-reload/README.md)
covers the final bias-free reload with L1 accumulation enabled.

## Upstream status

Adapted from [TT-Metal #61794](https://github.com/tenstorrent/tt-metal/pull/61794). Retire when
upstream passes cancellation, asymmetric and depthwise checks within the
same memory constraints.
