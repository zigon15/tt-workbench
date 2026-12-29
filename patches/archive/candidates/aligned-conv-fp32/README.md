# Aligned convolution accumulation

**Archived · aligned TT-XLA.** Enabling L1 accumulation introduced new
activation errors in the residual block.

## Problem

FP32 destination registers can still lose precision when convolution
stores a partial sum in BF16 between blocks.

## Solution

The candidate applied [TT-MLIR 02](../../../fixes/tt-mlir/02-conv-fp32/README.md) to request L1
accumulation for eligible BF16 convolutions with FP32 destinations.
Explicit settings are preserved. No dependencies.

## Validation

The eight aligned
configuration files passed with this candidate alone.

In the [8×8 block](../../../../docs/optimisations.md#aligned-convolution-isolation),
FP32 packing alone reproduced all 16 combined tensors, including two new
incorrect ReLU mask positions. Strict gradients failed.

## Performance

**Untimed · moderate risk.** Accumulation can change local buffer
requirements. Tracked peak memory and dispatch count were unchanged;
these measurements do not cover all kernel scratch space.

## Retirement decision

Keep native aligned packing selection. Revisit if a compiler or kernel
change preserves the corrected positions without new mask errors and
passes strict gradients. Suite `2c9a04eb` pins the original bytes and
base. The reference series still uses this patch.
