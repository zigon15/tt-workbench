# Dynamic residual additions

**Historical · reference TT-XLA.** Keep input-dependent shortcuts out of convolution bias preparation.

## Problem

With batch size one and a 1×1 feature map, a shortcut can have the same shape as a per-channel bias. In `conv(x) + shortcut(x)` the shortcut changes with each input. `ConvAddBias` could treat it as a prepared bias, failing the 32×32 tile check on 1×64 shards.

## Solution

For coincident shapes the [guard](tt-mlir/05-residual-guard.patch) checks argument metadata and retains the add for dynamic or untagged inputs. Constant and parameter-derived biases can still fuse.

## Performance

[ResNet-18 inference](../../../../docs/operator-results.md#isolated-residual-guard), median device-step cycles before → after:

| Input | Level 1 | Level 2 |
|---|---:|---:|
| 32×32 | 358,083 → 356,864 (−0.34%) | Compilation failed → 339,962 |
| 64×64 | 433,872 unchanged | 378,085 unchanged |
| 224×224 | 590,370 unchanged | 760,024 unchanged |

The recovered case has no valid speed comparison. At 32×32 the guarded graphs retained both the final residual adds and all 20 legitimate folds. Level 1 relative L2 rose from 1.131% to 1.158% within strict limits.

## Validation

`dynamic_residual_bias.mlir` covers projected and reversed shortcuts, an existing bias, transpose and 3D convolutions, constants, parameter expressions and inference BatchNorm. Five dynamic cases failed before the guard; all eight passed with it, plus five existing fusion files. The separate [layout failures](../../../fixes/layout-safety.md#validation) occurred with and without the guard.

## Retirement decision

Preserved for historical captures. Reassess if the current compiler folds a dynamic residual into convolution bias.

## Upstream status

Remove once upstream preserves both dynamic adds and legitimate folding. [TT-MLIR #3912](https://github.com/tenstorrent/tt-mlir/issues/3912) and [TT-Metal #24510](https://github.com/tenstorrent/tt-metal/issues/24510) describe related alignment errors with different shard shapes.
