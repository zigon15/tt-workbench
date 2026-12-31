# Native convolution slicing

**Candidate · aligned TT-XLA · TT-MLIR · [combined verification](../../../docs/optimisations.md#native-kernel-candidates).**

## Problem

The [standard split](../../fixes/conv-halo-capacity/README.md) checks the unsliced input. A boundary-crossing tile can exceed 65,535 pages even when TT-NN can execute the batch using DRAM slicing.

## Solution

The [replacement](tt-mlir/01-aligned-native-halo.patch) queries the mock Conv2d model for an otherwise oversized batch, including host weight preparation and automatic slicing. A successful query keeps the convolution intact. An unavailable or unsuccessful query retains the per-image rewrite. Keep [sliced weight packing](../../fixes/conv-sliced-weight-packing/README.md) and padding order fixes. The hardware page limit is unchanged.

## Performance

Unmeasured. The query adds compilation work. The [49 versus 77 calls](../../../docs/operator-results.md#aligned-input-filters) come from earlier AlexNet filter controls.

## Validation and limitations

**Native selection failed on build `6dd37c2d4c88`.** `halo_batch.mlir` passed both TT-NN and CPU fallback checks. `halo_native.mlir` still emitted three single-image convolutions plus `ttir.concat` for the 3×224×224×1 input. The CMake cache enables `TTMLIR_ENABLE_OPMODEL`, but `build.ninja` defines it only on the operation model library and other consumers, not the TTIR decomposition object. Linking the library to the final target leaves `canSliceInDram` compiled to `false`. The object has no references to the operation model.

The query models tiled DRAM before final layout selection; later optimizer choices and live L1 allocations can differ. Actual dispatches and filter gradients on AlexNet and ResNet-18 remain unverified. The separate [segmented halo candidate](../aligned-segmented-halo/README.md) models and executes per-image gathers in TT-NN.
