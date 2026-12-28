# Aligned convolution accumulation

[TT-MLIR 02](../../fixes/tt-mlir/02-conv-fp32/README.md) requests L1
accumulation for eligible BF16 convolutions with FP32 destinations.
Explicit settings are preserved. No dependencies. The eight aligned
configuration files passed with this candidate alone.

**Performance:** Unmeasured. The [compiler checks](../../../docs/stack-alignment.md#fix-audit)
do not establish kernel eligibility or partial-reload accuracy.
