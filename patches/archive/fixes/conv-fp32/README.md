# FP32 convolution partial sums

**Historical · reference TT-XLA on Blackhole.** Requires [correct reduction block counts](../../../fixes/conv-blocks/README.md).

## Problem

When convolution runs in blocks, the kernel can write a partial sum to local memory (L1) and reload it for the last block. FP32 destination registers alone cannot protect a value rounded during that write.

The cancellation test uses three exactly representable BF16 inputs:

| Stage | BF16 intermediate | FP32 intermediate |
|---|---:|---:|
| Compute 256 + 1 | 257 | 257 |
| Store and reload | 256 | 257 |
| Subtract 256 | **0** | **1** |

## Solution

The [TT-MLIR compute configuration pass](tt-mlir/02-conv-fp32.patch) requests L1 accumulation on eligible BF16 convolution and transpose convolution with FP32 destination registers when `packer_l1_acc` is unset. Explicit settings win. TT-NN determines kernel eligibility.

The [program factory](tt-metal/03-conv-partials.patch) checks whether the larger buffers fit. It can select FP32 storage even when the packer does not accumulate in L1, then configures the kernel to reload the stored format. The final output can still be BF16. The program cache key includes the storage format so an invocation with less free L1 can use a different program safely.

## Performance

**Unmeasured · moderate risk.** A stored FP32 partial needs twice the bytes per element of BF16. That leaves less L1 for other buffers and increases local traffic on a spill and reload. The effect on step cycles depends on how often the convolution uses this path. Packer accumulation can avoid explicit reloads.

## Validation

`test_two_block_partial_cancellation` and `test_width_sharded_partial_cancellation` in `test_conv2d_partials.py` expose lost residuals. The [aligned port](../../../../docs/stack-alignment.md#fix-audit) passed all three cancellation cases after 01 and 02 alone failed them. `set_compute_kernel_config/conv2d_packer_l1_acc_tristate.mlir` checks the compiler default and explicit disable. The [aligned experiment](../../candidates/aligned-conv-fp32/README.md) introduced new mask errors and is excluded from that stack.

## Limitations

The spill path excludes 1D depthwise convolution. If the extra buffer cannot fit, the original rounding risk remains. The separate [optional reload change](../../../performance/fp32-reload/README.md) covers the final bias-free reload with L1 accumulation enabled.

## Retirement decision

The shared stack excludes both changes because the ports introduced mask errors. Reconsider only with matched gradient and activation evidence.

## Upstream status

Adapted from [TT-Metal #61794](https://github.com/tenstorrent/tt-metal/pull/61794). See also [TT-Metal #61792](https://github.com/tenstorrent/tt-metal/issues/61792). Retire when upstream preserves both settings and passes cancellation, asymmetric, gradient and depthwise checks within the same memory constraints.
