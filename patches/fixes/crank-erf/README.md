# Error function in compiled Crank graphs

**Standard · TT-Crank / TT-MLIR · aligned level 0.** Support GELU backward.

## Problem

PyTorch decomposes the GELU derivative into operations including `aten.erf`.
Crank's compiled registry lacks this unary operation. Both transformer
backward graphs stop before returning gradients.

## Solution

[Lower erf](tt-mlir/01-erf.patch) through the native builder to `ttir.erf`
with the existing shape and element type. Forward GELU and eager dispatch
are unchanged. No other fix is required.

## Validation

`test_erf_lowering.py` covers tile and non-tile-aligned GELU derivatives.
See the [compiled controls](../../../docs/model-correctness.md#tt-crank-results).
The [first combined build](../../../docs/crank.md#compiled-operator-checks)
emitted `ttir.erf` in backward and passed all 18 Simple Transformer
parameter gradients. Both direct GELU derivative tests passed.
[ViT](../../../docs/crank.md#native-training-integration) passed all 39 tensors.

## Performance

**Untimed · low risk.** The extra unary dispatch is required by the
backward graph. The control has no completed backward timing.

## Limitations

Compiled graphs only. Does not enable other special functions.

## Upstream status

The aligned pin lacks compiled `erf`. Remove when the native lowering
passes both direct derivatives and both Transformer training checks.
