# Preserve explicit BF16 rounding

TT-MLIR `c282803f8` can fold FP32 → BF16 → FP32 to the original FP32 value.
StableHLO conversion leaves TTIR's `conservative_folding` at its default;
TTNN lacks the attribute. The [guard and regression](tt-mlir/01-preserve-bf16-roundtrip.patch)
preserve narrowing in both dialects and still fold lossless BF16 → FP32 → BF16.

**Performance:** [Campaign `af62136e`](../../../docs/optimisations.md#resnet-18-correctness-iteration-cost)
added only this guard to the residual and layout guards (`909a1640` →
`a9141318`). ResNet-18 32×32 inference stayed at 308,457 cycles. At 64×64,
one native training step returned identical values for all 64 tensors and
the same 55,366,579 cycles. Both builds failed strict checks (parameter
cosine 0.89458, norm ratio 0.98901, input gradient relative L2 49.04%).
No training speedup qualifies. Zero fallbacks. Peak RSS was 12.96/31.58
and 12.64/31.37 GiB respectively. Four other captures were skipped on pause.

The regression failed on the standard compiler and passed with existing
typecast tests on the [combined build](../../precision/training-forward/README.md#results).
The isolated compiler also passed the regression. Retire the guard
once both upstream canonicalisers preserve narrowing and matched checks pass.

## Focused check

The [rounding diagnostic](../../../models/src/tt_experiments/roundtrip.py)
makes the discarded bits observable in the output and gain gradient.
[CPU tests](../../../tests/test_bf16_roundtrip.py) check ties and the native
backward path. Run the same selection with `--candidate bf16-roundtrip`
in place of `--no-patches`:

```bash
uv run tt-profile suite --models bf16_roundtrip --backend ttsim --workers 1 \
  --tt-mode default --optimization-level 1 --precision bfloat16 --math-fidelity hifi4 \
  --fp32-acc --steps 1 --backward native --capture-mode minimal --no-patches
```
