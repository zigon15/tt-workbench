# p3-activation-fusion · Superseded

The [TT-XLA patch](tt-xla/01-enable-eltwise-activation-fusion.patch) enabled
TT-MLIR's native binary activation pass to absorb residual ReLU dispatches.

**Performance:** No isolated P3 measurement. The [2.9% reduction](../../../../docs/optimisations.md#workbench-optimisations)
on ResNet-18 64×64 inference versus native folding used the replacement switch.

**Replacement:** [compiler-controls](../../../performance/compiler-controls/README.md)
exposes `--eltwise-activation-fusion` without forcing it on. Revisit if that
switch stops reaching the pass. Transformer training has a [known gradient failure](../../../../docs/optimisations.md#fusion-experiments)
with the switch enabled.
