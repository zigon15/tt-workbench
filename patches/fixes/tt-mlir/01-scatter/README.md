# TT-MLIR 01 · Scatter update ordering

**Standard · all builds.** Keep each scatter update paired with its
destination during StableHLO conversion. Crank enters at TTIR and skips this pass.

## Problem

Nearest-neighbour upsampling backward accumulates values from several
output locations into each input. The expanded indices enumerate a whole
batch/channel window at each spatial position. Flattening `[N,C,H,W]`
directly would visit neighbouring columns before the next channel.

## Solution

The [TTIR lowering](01-scatter.patch) puts scatter dimensions before
window dimensions before flattening. For the example it uses `[H,W,N,C]`.
Updates whose window dimensions already come last skip the permutation.

## Validation

`Conversion/StableHLOToTTIR/scatter_op.mlir` covers leading,
interleaved and trailing windows. The [unpatched aligned compiler](../../../../docs/stack-alignment.md#fix-audit)
missed the first two permutations.

## Performance

**Reference cost unmeasured · moderate risk.** A materialised permutation
reads and writes the update tensor. On [aligned TT-XLA](../../../../docs/optimisations.md#aligned-cnn-layers),
8×8 decoder upsampling training took 873,708 median device cycles with
exact gradients. The failed control precludes a speed comparison.

## Upstream status

[TT-MLIR #8570](https://github.com/tenstorrent/tt-mlir/issues/8570).
Retire when upstream preserves all three orders and passes upsampling gradients.
