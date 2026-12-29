# TT-MLIR 02 · Convolution accumulation

**Standard · reference TT-XLA.** Request L1 accumulation for eligible
BF16 convolutions using FP32 destination registers.

## Problem

Convolution and transpose convolution can combine several blocks into
one output. Writing each block in BF16 can discard part of a sum before
the next block arrives. Setting the destination register precision leaves
the packer's accumulation policy unspecified.

## Solution

The [compute configuration pass](02-conv-fp32.patch)
requests L1 accumulation for these operations when `packer_l1_acc` is unset.
Explicit settings win. TT-NN determines kernel eligibility; see also
[TT-Metal 03](../../tt-metal/03-conv-partials/README.md) for partial reloads.
Related: [TT-Metal #61792](https://github.com/tenstorrent/tt-metal/issues/61792).

## Validation

`set_compute_kernel_config/conv2d_packer_l1_acc_tristate.mlir`
checks the default and explicit disable. The [aligned audit](../../../../docs/stack-alignment.md#fix-audit)
reproduced the missing default. The [aligned experiment](../../../archive/candidates/aligned-conv-fp32/README.md)
introduced new mask errors and is excluded from that stack.

## Performance

**Unmeasured · moderate risk.** Packer accumulation can avoid explicit
reloads, but wider partial sums compete for local memory. The chosen
kernel determines which effect applies.

## Upstream status

Retire when upstream preserves both settings and affected gradients pass.
