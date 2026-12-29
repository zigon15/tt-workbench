# p3-activation-fusion · Superseded

## Problem

A residual add followed by ReLU can write an intermediate tensor that
the next kernel immediately reads back.

## Solution

The [TT-XLA patch](tt-xla/01-enable-eltwise-activation-fusion.patch) enabled
TT-MLIR's native binary activation pass to absorb residual ReLU dispatches.

## Performance

**Unmeasured in isolation · low performance risk.** Fusing the activation
can avoid a launch but changes the binary kernel. The [2.9% reduction](../../../../docs/optimisations.md#workbench-optimisations)
on ResNet-18 64×64 inference versus native folding used the replacement switch.

## Validation

Transformer training has a [known gradient failure](../../../../docs/optimisations.md#fusion-experiments)
with the switch enabled.

## Retirement decision

[compiler-controls](../../../performance/compiler-controls/README.md)
exposes `--eltwise-activation-fusion` without forcing it on. Revisit if that
switch stops reaching the pass.
