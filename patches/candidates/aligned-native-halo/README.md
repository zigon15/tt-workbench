# Native convolution slicing

**Candidate · aligned TT-XLA · TT-MLIR · [combined verification](../../../docs/optimisations.md#native-kernel-candidates).**

## Problem

The [standard split](../../fixes/conv-halo-capacity/README.md) checks the unsliced input. A boundary-crossing tile can exceed 65,535 pages even when TT-NN can execute the batch using DRAM slicing.

## Solution

The [replacement](tt-mlir/01-aligned-native-halo.patch) queries the mock Conv2d model for an otherwise oversized batch, including host weight preparation and automatic slicing. A successful query keeps the convolution intact. An unavailable or unsuccessful query retains the per-image rewrite. Keep [sliced weight packing](../../fixes/conv-sliced-weight-packing/README.md) and padding order fixes. The hardware page limit is unchanged.

MLIR compiles `TTIRToTTIRDecompositionPass.cpp` in an object target separate from the library that links `TTNNOpModelLib`. The candidate adds `TTMLIR_ENABLE_OPMODEL` to that source's compile definitions only when the CMake option is enabled. With the option off, `canSliceInDram` still returns `false`. With it on, the TT-NN pipeline registers the device descriptor before decomposition; a missing descriptor still takes the split path.

The pass links `MLIRTTNNDialect` and extends the generated `getDependentDialects` only for TT-NN decomposition with the operation model enabled. This loads the layout attributes before the first query, even when the input contains only TTIR. CPU fallback and TT-Metal decomposition retain their generated dependencies.

## Performance

Unmeasured. The query adds compilation work. The [49 versus 77 calls](../../../docs/operator-results.md#aligned-input-filters) come from earlier AlexNet filter controls.

## Validation and limitations

**Control `4cab2ffe`, build `6dd37c2d4c88`.** `halo_batch.mlir` passed both TT-NN and CPU fallback checks. On the Blackhole mock, `halo_native.mlir` emitted three single-image convolutions plus `ttir.concat` for the 3×224×224×1 input. The CMake cache enabled `TTMLIR_ENABLE_OPMODEL`, but the decomposition object lacked the definition and had no references to the operation model.

**Source-specific definition `0404204e`, build `26b498b77765`.** Only the native halo CMake hunk changed in the four-candidate series. The generated Ninja rule defines `TTMLIR_ENABLE_OPMODEL` for the pass. `nm -C` on the object confirms references to `isMockDevice()` and `OpModel<Conv2dOp>::getOpConstraints`. The Transformer MLP matched all six tensors from `4cab2ffe` exactly, with 53 calls, no fallbacks and 0.78 GiB peak host RSS of 5 GiB reserved.

**Standalone compilation failure.** The first query reached the device guard, where simulator slow dispatch exposed 10×12 workers against the built-in 10×11 Blackhole descriptor. With the [compiler mock isolated from simulator dispatch](../../README.md#standalone-regressions), runner `7702a2a22483` reproduced the original split on `4cab2ffe`. On `0404204e` it passed grid validation, then aborted constructing `TensorMemoryLayoutAttr` in `canSliceInDram`. The generated decomposition pass registered only TTIR. The full TT-NN pipeline also includes passes that declare the TT-NN dialect, so this standalone failure does not establish a model crash.

**Pass with both dependencies `945ddb16`** (snapshot `cb1000b9a766`, series `59e45cead998`, build `a850623e495a`). `halo_native.mlir` kept the batched convolution with output `3×11×11×64` and no per-image slices or concat. `halo_batch.mlir` passed TT-NN and CPU fallback checks. Without a device descriptor the TT-NN pass kept 65,535 pages intact and split 65,536. Tile-aligned outputs and oversized single images retained the original validation path. Readback FileCheck and the segmented geometry test also passed.

Tiny CNN 8×8 was the only model repeated after declaring the dialect dependency. One cold level 2 native training step with one worker matched all four tensors from `14de9d61` exactly, including the [two pre-existing gradient mismatches](../aligned-native-readback/README.md#validation-and-limitations). The direct readback remained at `1000448`, with 58 calls, no fallbacks, 10,617,372 tracked peak live bytes and 0.80 GiB peak host RSS of 5 GiB reserved. This model does not trigger oversized halos.

The query models tiled DRAM before final layout selection; later optimizer choices and live L1 allocations can differ. Actual dispatches and filter gradients on AlexNet and ResNet-18 remain unverified. The separate [segmented halo candidate](../aligned-segmented-halo/README.md) models and executes per-image gathers in TT-NN.
