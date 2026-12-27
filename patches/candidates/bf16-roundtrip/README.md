# Preserve explicit BF16 rounding

On TT-MLIR `c282803f8`, canonicalization can replace FP32 → BF16 → FP32
with the original FP32 value, dropping the requested rounding. TTIR has a
`conservative_folding` attribute, but the StableHLO conversion uses the
default and TTNN lacks that attribute. The [candidate and regression](tt-mlir/01-preserve-bf16-roundtrip.patch)
guard both canonicalizers. Lossless BF16 → FP32 → BF16 still folds.

From a clean [simulator checkout](../../../docs/reference.md#blackhole-simulator-and-tt-xla):

```sh
uv run tt-profile campaign validate benchmarks/campaigns/training-forward-validation.json
uv run tt-profile campaign run benchmarks/campaigns/training-forward-validation.json --background
```

Compare `layout` with `roundtrip` to isolate this fix, then compare
`roundtrip` with `precise` for the optional arithmetic changes. Select
`--candidate bf16-roundtrip` separately in a suite. The guard can affect
both inference and training.

The regression failed on both dialects on the standard compiler. It passed
on the [historical combined build](../../precision/training-forward/README.md#results)
along with existing typecast tests. Independent workload validation is
pending. Review on upgrades and retire the patch once both upstream
canonicalizers preserve the narrowing and matched checks pass.
