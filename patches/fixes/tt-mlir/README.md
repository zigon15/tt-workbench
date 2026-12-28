# TT-MLIR standard fixes

Reference pin `c282803f8`. See [regression and removal rules](../README.md#reproducing-and-retiring-fixes).

## TT-MLIR 01

[Scatter update ordering](01-scatter.patch) fixes misdirected upsampling
gradients. It puts scatter dimensions before window dimensions so flattened
updates follow the expanded indices. Related: [#8570](https://github.com/tenstorrent/tt-mlir/issues/8570).

**Regression:** `scatter_op.mlir` covers leading, interleaved and trailing
windows. **Performance:** Unmeasured; reordered inputs can require a permutation.

## TT-MLIR 02

[Convolution accumulation](02-conv-fp32.patch) requests L1 accumulation
for BF16 convolution and transpose convolution with FP32 destinations.
Otherwise a block boundary can round partial sums. Explicit settings win.
See [TT-Metal #61792](https://github.com/tenstorrent/tt-metal/issues/61792).

**Regression:** `conv2d_packer_l1_acc_tristate.mlir` checks the default and
explicit disable. **Performance:** Unmeasured.

## TT-MLIR 03

[BatchNorm buffer isolation](03-batch-norm.patch) separates shared initial
statistics before in-place writes so one layer cannot overwrite another
layer's backward state. Related: [#8561](https://github.com/tenstorrent/tt-mlir/issues/8561).

**Regression:** `batch_norm_training_test.mlir` checks shared initial values.
**Performance:** Unmeasured. The [aligned diagnostic](../../../docs/optimisations.md#aligned-batchnorm)
tested this together with a variance correction and had timing disabled.

## TT-MLIR 04

[Fused attention precision](04-sdpa-config.patch) (formerly `sdpa-config`)
propagates the SDPA compute configuration through decomposition, op-model
validation, code generation, FlatBuffers and runtime dispatch. Previously the
[SDPA runtime](https://github.com/tenstorrent/tt-mlir/pull/5092) silently
used HiFi2 without FP32 accumulation for a HiFi4/FP32 request.

Explicit op fields win. Unset configurations keep TT-NN defaults; partial
configurations without fidelity use HiFi2. Decode and chunked operations
are separate. Rebuild compiler and runtime together: old readers can ignore
the appended field. Remove once upstream passes the same validation,
serialization and dispatch checks.

**Regression:** `set_compute_kernel_config/sdpa.mlir` covers shared, explicit,
partial and unset settings. [Dispatch tests](../../../tests/test_sdpa_precision.py)
check the requested precision. **Performance:** [Isolated validation](../../../docs/optimisations.md#sdpa-config-validation)
found identical Focus training cycles and gradients. The inference control
used lower precision. The 33.1% Transformer saving includes attention and
GELU fusion, which remain opt-in.

## TT-MLIR 05

[Dynamic residual additions](05-residual-guard.patch) (formerly `residual-guard`)
protects batch-one 1×1 shortcuts that have the same shape as a convolution
bias. `ConvAddBias` could send an input-dependent tensor through bias
preparation, failing the 32×32 tile check on 1×64 shards. For coincident
shapes, the fix checks argument metadata and retains the add for dynamic or
untagged inputs. Constant and parameter-derived biases can still fuse.

**Regression:** `dynamic_residual_bias.mlir` covers projected and reversed
shortcuts, an existing bias, transpose and 3D convolutions, constants,
parameter expressions and inference BatchNorm. Five dynamic cases failed
before the guard; all eight passed with it, plus five existing fusion files.
Remove once upstream preserves both dynamic adds and legitimate folding.
[TT-MLIR #3912](https://github.com/tenstorrent/tt-mlir/issues/3912) and
[TT-Metal #24510](https://github.com/tenstorrent/tt-metal/issues/24510)
describe related alignment errors with different shard shapes.

**Performance:** [ResNet-18 32×32 inference](../../../docs/optimisations.md#isolated-residual-guard)
used 0.34% fewer cycles at level 1. Level 2 recovered from a compilation
failure. Both levels were unchanged at 64×64 and 224×224. The separate
[layout failures](../../candidates/layout-safety/README.md#validation)
occurred with and without the guard.

## TT-MLIR 06

[Preserve explicit BF16 rounding](06-bf16-roundtrip.patch) (formerly
`bf16-roundtrip`) prevents TTIR and TTNN from folding FP32 → BF16 → FP32
to the original FP32 value. Widening cannot recover discarded bits.
The lossless BF16 → FP32 → BF16 sequence can still fold. Remove when both
upstream canonicalisers preserve narrowing and affected workloads pass.

**Regression:** `preserve_bf16_roundtrip.mlir` checks both dialects and the
reverse sequence. The [diagnostic](../../../models/src/tt_experiments/roundtrip.py)
and [CPU tests](../../../tests/test_bf16_roundtrip.py) expose the rounding
boundary in outputs and gradients. For inference use `--forward-only`
in place of `--backward native`:

```bash
uv run tt-profile suite --models bf16_roundtrip --backend ttsim --workers 1 \
  --tt-mode default --optimization-level 1 --precision bfloat16 --math-fidelity hifi4 \
  --fp32-acc --steps 1 --backward native --capture-mode minimal --no-patches
```

**Performance:** [Isolated validation](../../../docs/optimisations.md#focused-correctness-checks)
showed unchanged ResNet-18 cycles and gradients, including the existing
training mismatch. The rounding diagnostic required extra casts; its device
cost was not timed. This fix does not enable optional arithmetic changes.
