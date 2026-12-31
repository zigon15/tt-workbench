# Explicit BF16 rounding

**Standard · TT-MLIR · all stacks.** Preserve explicit narrowing in compiled graphs.

## Problem

Consider `257` in FP32. Casting to BF16 rounds it to 256 under ties-to-even. Widening to FP32 still gives 256. Deleting both casts restores 257, which changes the result of a later subtraction and can change gradients.

## Solution

The [cast guard](tt-mlir/06-bf16-roundtrip.patch) prevents TTIR and TTNN from folding FP32 → BF16 → FP32 to the original FP32 value. Widening cannot recover discarded bits. The lossless BF16 → FP32 → BF16 sequence can still fold. The existing `to_tensor_spec` guard covers layout conversions only.

## Validation

`preserve_bf16_roundtrip.mlir` checks both dialects and the reverse sequence. The [diagnostic](../../../models/src/tt_experiments/roundtrip.py) and [CPU tests](../../../tests/test_bf16_roundtrip.py) expose the rounding boundary in outputs and gradients. For inference use `--forward-only` in place of `--backward native`:

```bash
uv run tt-profile suite --purpose verification --models bf16_roundtrip --backend ttsim --workers 1 \
  --tt-mode default --optimization-level 1 --precision bfloat16 --math-fidelity hifi4 \
  --fp32-acc --steps 1 --backward native --capture-mode minimal --no-patches
```

On aligned TT-MLIR, both narrowing tests failed without the guard and passed with it. With [Crank training BatchNorm](../crank-batch-norm/README.md), the [singleton check](../../../docs/crank.md#batchnorm-saved-statistics) resolved all 15 failing elements and both spatial controls passed. [ResNet-18](../../../docs/crank.md#resnet-18-isolation) uses the same rounded inverse standard deviation in forward and backward. All 80 [local checks](../../../docs/crank.md#local-batchnorm-and-relu-checks) pass despite a whole-model gradient discrepancy.

## Performance

**Reference TT-XLA.** [Adding the guard to the residual and layout fixes](../../../docs/operator-results.md#focused-correctness-checks) left ResNet-18 32×32 inference at 308,457 cycles. Native 64×64 training returned identical tensors at 55,366,579 cycles with the same strict failure.

**Diagnostic timing unmeasured · moderate risk.** Retaining casts increased calls from 9 to 11 in inference and 18 to 22 in training. Output relative L2 fell from 46.59% to zero; gain-gradient error fell from 53.38% to zero. This fix does not enable optional arithmetic changes.

**Crank.** [Isolated BatchNorm](../../../docs/crank.md#batchnorm-saved-statistics) added 5–7 calls and 1–8 KiB of tracked peak storage. Device cycles are unknown.

## Limitations

Only FP32 → BF16 → FP32. Aligned TT-XLA shares the compiler guard; its device behaviour was not separately measured.

## Upstream status

Remove when both upstream canonicalisers preserve narrowing and affected workloads pass.
