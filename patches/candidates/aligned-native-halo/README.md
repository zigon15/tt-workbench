# Native convolution slicing

**Candidate · TT-XLA and TT-Crank · TT-MLIR · [level 0 verification](#level-0-grid-validation) · [combined verification](../../../docs/optimisations.md#native-kernel-candidates).**

## Problem

The [standard split](../../fixes/conv-halo-capacity/README.md) checks the unsliced input. A boundary-crossing tile can exceed 65,535 pages even when TT-NN can execute the batch using DRAM slicing.

## Solution

Apply [the inverse of the standard guard](tt-mlir/00-restore-base.patch) first in the private build.

The [replacement](tt-mlir/01-aligned-native-halo.patch) queries the mock Conv2d model for an otherwise oversized batch, including host weight preparation and automatic slicing. A successful query keeps the convolution intact. A missing descriptor or a returned constraint error retains the per-image rewrite. A fatal error during device initialisation bypasses this fallback. Keep [sliced weight packing](../../fixes/conv-sliced-weight-packing/README.md) and padding order fixes. The hardware page limit is unchanged.

MLIR compiles `TTIRToTTIRDecompositionPass.cpp` in an object target separate from the library that links `TTNNOpModelLib`. The candidate adds `TTMLIR_ENABLE_OPMODEL` to that source's compile definitions only when the CMake option is enabled. With the option off, `canSliceInDram` still returns `false`. With it on, the TT-NN pipeline registers the device descriptor before decomposition; a missing descriptor still takes the split path.

The pass links `MLIRTTNNDialect` and extends the generated `getDependentDialects` only for TT-NN decomposition with the operation model enabled. This loads the layout attributes before the first query, even when the input contains only TTIR. CPU fallback and TT-Metal decomposition retain their generated dependencies.

## Performance

**Unranked filter diagnostics.** [Matched settings](../../../docs/optimisations.md#native-kernel-candidates), one exclusive worker, level 1, standard `c75f2a82` → native halo alone `24b57eb2`. The four-candidate build `15fdaa3c` produced identical device spans, summed dispatch cycles, dispatch counts, peak live bytes and backward runtime IR to native halo alone. Timing covered every call, with no CPU fallbacks. All seven outputs and gradients matched across the three builds, including the [strict CPU discrepancies](#input-filter-selection). These measurements cover isolated layers; they cannot establish a whole-model speedup.

| Blackhole TT-Sim | AlexNet input filter | ResNet-18 input filter |
|---|---:|---:|
| Device span, cycles | 7,123,251 → 2,543,574 | 21,910,512 → 21,910,512 |
| Summed dispatch cycles | 7,031,038 → 2,482,810 | 21,826,065 → 21,826,065 |
| Dispatch gap cycles | 92,213 → 60,764 | 84,447 → 84,447 |
| Calls | 77 → 49 | 59 → 59 |
| Tracked peak live bytes | 47,190,400 → 47,190,400 | 80,396,248 → 80,396,248 |
| Peak host RSS / reservation, GiB | 1.05 / 32.16 → 1.05 / 10.95 | 1.11 / 32.16 → 1.10 / 10.95 |

AlexNet's forward span stayed at 60,023 cycles. Across backward, convolution dispatches fell from eight to four (5,821,452 → 1,948,397 summed cycles), padded slices from eight to four (752,279 → 251,501) and halo calls from eight to four (262,775 → 108,226). The removed concat itself cost only 230 cycles. The dominant change was processing all three images together in each height slice. ResNet-18 retained the split and identical device costs. The isolated run had less available host RAM than the controls. The four-candidate run peaked at 1.06 and 1.11 GiB of 32.30 GiB reserved. The early query adds compiler work; its isolated host cost was not measured.

## Validation

**Control `4cab2ffe`, build `6dd37c2d4c88`.** `halo_batch.mlir` passed both TT-NN and CPU fallback checks. On the Blackhole mock, `halo_native.mlir` emitted three single-image convolutions plus `ttir.concat` for the 3×224×224×1 input. The CMake cache enabled `TTMLIR_ENABLE_OPMODEL`, but the decomposition object lacked the definition and had no references to the operation model.

**Source-specific definition `0404204e`, build `26b498b77765`.** Only the native halo CMake hunk changed in the four-candidate series. The generated Ninja rule defines `TTMLIR_ENABLE_OPMODEL` for the pass. `nm -C` on the object confirms references to `isMockDevice()` and `OpModel<Conv2dOp>::getOpConstraints`. The Transformer MLP matched all six tensors from `4cab2ffe` exactly, with 53 calls, no fallbacks and 0.78 GiB peak host RSS of 5 GiB reserved.

**Standalone compilation failure.** The first query reached the device guard, where simulator slow dispatch exposed 10×12 workers against the built-in 10×11 Blackhole descriptor. With the [compiler mock isolated from simulator dispatch](../../README.md#standalone-regressions), runner `7702a2a22483` reproduced the original split on `4cab2ffe`. On `0404204e` it passed grid validation, then aborted constructing `TensorMemoryLayoutAttr` in `canSliceInDram`. The generated decomposition pass registered only TTIR. The full TT-NN pipeline also includes passes that declare the TT-NN dialect, so this standalone failure does not establish a model crash.

**Pass with both dependencies `945ddb16`** (snapshot `cb1000b9a766`, series `59e45cead998`, build `a850623e495a`). `halo_native.mlir` kept the batched convolution with output `3×11×11×64` and no per-image slices or concat. `halo_batch.mlir` passed TT-NN and CPU fallback checks. Without a device descriptor the TT-NN pass kept 65,535 pages intact and split 65,536. Tile-aligned outputs and oversized single images retained the original validation path. Readback FileCheck and the segmented geometry test also passed.

The initial build check used Tiny CNN 8×8. One cold level 2 native training step with one worker matched all four tensors from `14de9d61` exactly, including the [two pre-existing gradient mismatches](../aligned-native-readback/README.md#validation). The direct readback remained at `1000448`, with 58 calls, no fallbacks, 10,617,372 tracked peak live bytes and 0.80 GiB peak host RSS of 5 GiB reserved. This model does not trigger oversized halos.

### Input filter selection

The [aligned input filters](../../../benchmarks/presets/aligned-input-filters.json) ran one cold level 1 native training step at BF16, HiFi4/FP32, seed 7, with one exclusive worker. Standard `4dba09a5` and combined `8d0175f3` returned all seven tensors without CPU fallback. Every output and gradient matched its counterpart exactly. Both weight gradients retained their [pre-existing strict failures](../../../docs/model-correctness.md#input-convolution-checks); no error was new or worse. Peak host RSS was at most 1.03 GiB against at least 32.11 GiB reserved.

| Input filter | Strict CPU BF16 | Unchanged weight errors | Weight cosine / norm ratio | Relative L2 |
|---|---:|---:|---:|---:|
| AlexNet 1×3×224×224 | 3/4 | 723 | 0.999961 / 1.000063 | 0.885% |
| ResNet-18 2×3×224×224 | 2/3 | 700 | 0.999923 / 0.999739 | 1.244% |

The early query models tiled DRAM before final layout selection. In `4dba09a5` the standard guard split both filter gradients. In `8d0175f3` the final paths differed:

- **AlexNet, 1×3×224×224.** The weight gradient kept one batch of three. Runtime IR `%13` and `%14` prepared the weights and convolved with `dram_height, 0` and block height 1024. Padded slices `166912` and `172032` read all three images over rows `[0,220)` and `[4,224)`. Writes `171008` and `176128` covered output rows `[0,6)` and `[6,11)` for the full batch. Ordinary height slicing handled the gradient without a graph concat.
- **ResNet-18, 2×3×224×224.** The operation model exhausted seven height slices with 1,395,712 bytes of available L1. The compiler retained three single-image convolutions (`%17`, `%24`, `%31`) and concat (`%33`). Dispatches `242688`, `251904`, `261120` and `264192` confirm the split. This remains a necessary fallback for the tested configuration.

The timed pair reproduced both paths. Neither trace verifies [per-image TT-NN gathers](../aligned-segmented-halo/README.md#validation).

### Native halo alone

`ce377b76` selected only `aligned-native-halo` (series `bd23fc203d1f`, build `93bb58667528`) on the same snapshot `4ae4d843f156` as both level 1 controls. The TT-Metal source tree matched the standard build. Both compiler regressions passed, including the native, fallback and page boundary cases. Both backward runtime IR files matched `8d0175f3` byte for byte. AlexNet writes `154624` and `159744` covered all three images; ResNet-18 retained concat `264192`. Ordinary TT-NN slicing suffices for the observed AlexNet path.

All seven tensors matched both `4dba09a5` and `8d0175f3` exactly, with the same strict discrepancies, zero CPU fallbacks and unchanged peak live bytes. Peak host RSS was 0.95 GiB for AlexNet and 1.01 GiB for ResNet-18 against 11.24 GiB reserved for each exclusive run.

### Level 0 grid validation

**Original regression.** Level 0 AlexNet input filter, standard `cdf00abf` → native halo alone `57d41082`. Both used snapshot `4ae4d843f156`, identical fixtures and CPU references, and one untimed native BF16 training step at HiFi4/FP32, seed 7, one worker. Backward TTIR matched byte for byte. Forward outputs passed strict CPU checks and matched each other exactly.

The standard build split the filter gradient into three convolutions and concatenated them at dispatch `57344`. All 63 calls completed without CPU fallback. Input and bias gradients passed, and the weight gradient retained the known mismatch. Tracked peak live memory was 46,135,228 bytes; peak host RSS was 0.93 GiB of 10.83 GiB reserved. The candidate aborted during compilation after 11 forward calls. All three gradients were missing. Peak host RSS reached 0.88 GiB of 10.74 GiB reserved before the abort. Fallback coverage and complete device cost are unavailable.

TT-MLIR runs TTIR decomposition even when the optimiser is disabled. Workbench originally applied the [P150 descriptor overlay](../../../docs/setup.md#compatibility) only at levels 1 and 2. On the same build, `ce377b76` used harvest mask `0x40`, leaving 13 of 14 worker columns available. At level 0 `57d41082` had no overlay. `canSliceInDram` opened the unmodified slow-dispatch mock with mask `0xc0`, leaving 12 columns. `SingletonDeviceContext::validateComputeGridAgainstSystemDesc` rejected the mismatch with PJRT's 10×13 descriptor before the constraint query could return an error. The [standalone compiler check](../../README.md#standalone-regressions) uses a different, internally consistent 10×11 grid.

**Resolved by the worker descriptor.** [Workbench's grid correction](../../../docs/setup.md#compatibility) at level 0 (snapshot `db6d5ebfa876`) reused the same compiler binaries, fixtures and numerical settings. Standard `c114c44a` retained the original split and matched `cdf00abf` exactly. Native halo `3b5a7ac9` opened a 13×10 mock and emitted one batched `ttnn.conv2d` at `%15`. TT-NN chose two height slices at runtime. Writes `47104` and `52224` covered all three images through rows 6 and 11. No concat or CPU fallback remained. Dispatches fell from 63 to 51 with unchanged tracked peak live memory of 46,135,228 bytes. Peak host RSS was 0.92 GiB on both builds against 10.47 and 11.24 GiB reserved. Device cycles were not recorded.

All four tensors matched between the corrected runs. Three passed strict CPU BF16 checks. The same 723 weight-gradient elements failed on both builds, with cosine 0.999961, norm ratio 1.000063 and relative L2 0.885%. The grid correction restores backward without a level-specific compiler bypass. It leaves the standard geometry rule intact; native halo is still needed to avoid the unnecessary AlexNet split with that rule in place. Retain the per-image fallback for [ResNet-18 at level 1](#input-filter-selection).

The saved standard AlexNet level 0 graph `7632562a` contains the same weight-gradient geometry. Whole-model execution with the candidate remains untested. The shared TT-NN pipeline is also used by Crank, which does not select this XLA candidate. CPU fallback and TT-Metal decomposition skip the query.
