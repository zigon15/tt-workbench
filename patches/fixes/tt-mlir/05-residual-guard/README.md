# TT-MLIR 05 · Dynamic residual additions

The [residual guard](05-residual-guard.patch) (formerly `residual-guard`)
protects batch-one 1×1 shortcuts with the same shape as a convolution
bias. `ConvAddBias` could send an input-dependent tensor through bias
preparation, failing the 32×32 tile check on 1×64 shards. For coincident
shapes, it now checks argument metadata and retains the add for dynamic
or untagged inputs. Constant and parameter-derived biases can still fuse.

**Regression:** `dynamic_residual_bias.mlir` covers projected and reversed
shortcuts, an existing bias, transpose and 3D convolutions, constants,
parameter expressions and inference BatchNorm. Five dynamic cases failed
before the guard; all eight passed with it, plus five existing fusion files.
Remove once upstream preserves both dynamic adds and legitimate folding.
[TT-MLIR #3912](https://github.com/tenstorrent/tt-mlir/issues/3912) and
[TT-Metal #24510](https://github.com/tenstorrent/tt-metal/issues/24510)
describe related alignment errors with different shard shapes.

**Performance:** [ResNet-18 32×32 inference](../../../../docs/optimisations.md#isolated-residual-guard)
used 0.34% fewer cycles at level 1. Level 2 recovered from a compilation
failure. Both levels were unchanged at 64×64 and 224×224. The separate
[layout failures](../../../candidates/layout-safety.md#validation)
occurred with and without the guard.
