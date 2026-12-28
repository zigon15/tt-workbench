# TT-MLIR 02 · Convolution accumulation

BF16 convolution and transpose convolution can round partial sums at block
boundaries even with FP32 destinations. The [compute configuration pass](02-conv-fp32.patch)
requests L1 accumulation for these operations when `packer_l1_acc` is unset.
Explicit settings win. TT-NN determines kernel eligibility; see also
[TT-Metal 03](../../tt-metal/03-conv-partials/README.md) for partial reloads.
Related: [TT-Metal #61792](https://github.com/tenstorrent/tt-metal/issues/61792).

**Regression:** `set_compute_kernel_config/conv2d_packer_l1_acc_tristate.mlir`
checks the default and explicit disable. The [aligned audit](../../../../docs/stack-alignment.md#fix-audit)
reproduced the missing default. Retire when upstream preserves both cases
and affected convolution gradients pass.

**Performance:** Unmeasured.
