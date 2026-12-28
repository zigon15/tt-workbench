# Aligned convolution accumulation

[TT-MLIR 02](../../fixes/tt-mlir/02-conv-fp32/README.md) requests L1
accumulation for eligible BF16 convolutions with FP32 destinations.
Explicit settings are preserved. No dependencies. The eight aligned
configuration files passed with this candidate alone.

**Performance:** Untimed. In the [8×8 block](../../../docs/optimisations.md#aligned-convolution-isolation),
FP32 packing alone reproduced all 16 combined tensors, including two new
incorrect ReLU mask positions. Strict gradients failed. Tracked peak
memory and dispatch count were unchanged.
