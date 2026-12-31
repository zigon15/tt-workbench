# Saved BatchNorm statistics

**Standard · aligned TT-XLA and TT-Crank FlatBuffer runtime.** Distinguish a request to save training statistics from a running-average update.

## Problem

On `7dfb8586`, StableHLO expects population statistics in both saved buffers. An ordinary BatchNorm with momentum 1 also replaces both buffers, but applies a sample correction to variance. Momentum alone cannot tell the runtime which contract the graph needs.

## Solution

The [lowering and runtime fix](tt-mlir/04-save-population-variance.patch) carries `save_batch_stats` through reshaping, TTNN conversion and FlatBuffer serialization. Only marked operations call the [TT-Metal helper](tt-metal/01-save-population-variance.patch) to save population variance before BF16 rounding. The public BatchNorm API and unmarked training graphs retain the sample correction for running updates.

## Dependencies

Rebuild compiler and runtime together and recompile graphs.

Apply after [buffer isolation](../batch-norm/README.md). Only XLA needs the [wheel correction](../batch-norm-running-var/README.md).

## Validation

The patch tests marked StableHLO, unmarked unit momentum and absolute variance error. The [two-layer diagnostic](../../../docs/operator-results.md#aligned-batchnorm) went from 7/20 to 20/20 strict checks. Public API regressions cover training, inference and aliased buffers.

## Performance

With Metal 01 and private buffers, isolated 8×8 ResNet-18 BatchNorm training took [274,827 vs 277,824 median cycles](../../../docs/operator-results.md#aligned-cnn-layers) on the aligned control. Calls fell from 87 to 86 and tracked peak live memory stayed at 3,246,336 bytes. **Shared copies untimed · low risk** for a single layer because it needs no private copy. The [block](../../../docs/operator-results.md#aligned-resnet-18-block) still fails strict gradients.

## Upstream status

Retire when upstream preserves saved statistics and applies one correction to running variance.
