# sdpa-precision · No consistent gain

## Problem

The streaming v2 attention kernel required a different accumulation
mode. Changing precision globally would also change every other matmul
and obscure the cost of attention.

## Solution

The [TT-MLIR override](tt-mlir/01-isolate-sdpa-precision.patch) followed
[TT-MLIR 04](../../../fixes/tt-mlir/04-sdpa-config/README.md) and changed only fused
attention. The saved `hifi4-bf16` and `hifi2-bf16` trials disabled FP32
destination accumulation to select streaming v2.

## Performance

[Simple Transformer 32×64 inference](../../../../docs/optimisations.md#fused-attention-precision),
same fused build:

| Attention settings | Median cycles | Change vs HiFi4/FP32 |
|---|---:|---:|
| HiFi4/FP32 | 42,215 | Baseline |
| HiFi4/BF16 | 42,256 | +41 cycles |
| HiFi2/BF16 | 42,299 | +84 cycles |

## Validation

All three passed. Full traces and screens ranked them differently.
No training graph dispatched SDPA.
[Dispatch tests](../../../../tests/test_sdpa_precision.py) cover both overrides.

## Retirement decision

Use shared HiFi4/FP32 on the standard reference build. Revisit if kernel
support or longer sequences change the trade-off. Campaign `ed7a275c` on
Workbench `0c29892` recorded the original screens. Use [saved snapshots](../../../README.md#saved-selections)
on that original base for reruns.
