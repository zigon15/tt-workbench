# Preserve explicit BF16 rounding

TT-MLIR `c282803f8` can fold FP32 → BF16 → FP32 to the original FP32 value.
StableHLO conversion leaves TTIR's `conservative_folding` at its default;
TTNN lacks the attribute. The [guard and regression](tt-mlir/01-preserve-bf16-roundtrip.patch)
preserve narrowing in both dialects and still fold lossless BF16 → FP32 → BF16.

**Performance:** Untimed. The combined training trial also changed the
forward accumulation order, so the guard's independent effect is unknown.

The regression failed on the standard compiler and passed with existing
typecast tests on the [combined build](../../precision/training-forward/README.md#results).
Compare `layout` with `roundtrip` in the [training forward campaign](../../../benchmarks/campaigns/training-forward-validation.json)
to isolate the guard. It can affect both inference and training. Retire it
once both upstream canonicalisers preserve narrowing and matched checks pass.
