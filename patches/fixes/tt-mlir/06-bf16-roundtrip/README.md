# TT-MLIR 06 · Explicit BF16 rounding

The [cast guard](06-bf16-roundtrip.patch) (formerly `bf16-roundtrip`)
prevents TTIR and TTNN from folding FP32 → BF16 → FP32 to the original
FP32 value. Widening cannot recover discarded bits. The lossless
BF16 → FP32 → BF16 sequence can still fold. Remove when both upstream
canonicalisers preserve narrowing and affected workloads pass.

**Regression:** `preserve_bf16_roundtrip.mlir` checks both dialects and
the reverse sequence. The [diagnostic](../../../../models/src/tt_experiments/roundtrip.py)
and [CPU tests](../../../../tests/test_bf16_roundtrip.py) expose the rounding
boundary in outputs and gradients. For inference use `--forward-only`
in place of `--backward native`:

```bash
uv run tt-profile suite --models bf16_roundtrip --backend ttsim --workers 1 \
  --tt-mode default --optimization-level 1 --precision bfloat16 --math-fidelity hifi4 \
  --fp32-acc --steps 1 --backward native --capture-mode minimal --no-patches
```

**Performance:** [Isolated validation](../../../../docs/optimisations.md#focused-correctness-checks)
showed unchanged ResNet-18 cycles and gradients, including the existing
training mismatch. The rounding diagnostic required extra casts; its device
cost was untimed. This fix does not enable optional arithmetic changes.
