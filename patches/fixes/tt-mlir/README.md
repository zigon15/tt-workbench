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
