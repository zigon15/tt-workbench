# Sliced convolution weight packing

**Standard · TT-NN · both TT-XLA stacks and TT-Crank.** Pack weights for the layout consumed by a sliced convolution. No optional dependencies.

## Problem

TT-NN's `run_sliced_op` converts tiled DRAM input into row-major L1 shards with `padded_slice`. During weight preparation, `get_opt_block_config` infers slicing from the buffer type. It sees L1 and the original tiled layout, so it sizes each filter row for a multiple of 32 input channels. Channel padding already uses the resolved slice count and shard width. When these calculations disagree, the packer inserts excess space after each filter row. Device weight validation misses the incorrect row stride.

In [the AlexNet filter capture](../conv-halo-capacity/README.md#native-layer-gradients) `bce25f39`, both height slices use eight channels per input position. The reader consumes 55 × 8 values rounded up to 448 per filter row. Preparation spaces successive rows 55 × 32 = 1,760 values apart.

## Solution

After resolving multiple slices, the [patch](tt-metal/08-conv-sliced-weight-packing.patch) uses the row-major slice layout for the remaining preparation calculations. The slice search still sees the original input. One slice keeps the original layout because `run_sliced_op` passes the input directly to the L1 operation. No device kernel, input conversion or compiler default changes.

## Validation

### Aligned backend

The [aligned one-hot and native checks](../../../docs/operator-results.md#aligned-input-filters) recovered all 6,493 incorrect samples. With packing alone, AlexNet's first filter weight cosine rose from 0.032223 to 0.999961. All remaining 723 elementwise failures matched the independent row-major path exactly. This verifies packing; [whole-model gradient errors](../../../docs/model-correctness.md#alexnet-training) remain open.

### Host packing

The [host regression](tt-metal/tests/test_conv_sliced_weight_packing.cpp) compiled the preparation code with and without the patch on TT-Metal `7abf5547`, using the Blackhole P150 mock, BF16, HiFi4 and FP32 accumulation. It checks height-sharded block dimensions and replays the 55×55 one-hot filters from the native host packer against the saved activation reader geometry.

| Check | Before 08 | With 08 |
|---|---:|---:|
| Matching block sizes | 6/12 | 12/12 |
| 55×55 tiled input, automatic height slicing: tiles per filter row | 55 | 14 |
| Packed matrix rows | 96,800 | 24,640 |
| Incorrect one-hot outputs / 7,744 | 6,493 | 0 |
| Maximum absolute error | 251 | 0 |

The control replay matches both reported error locations from the [TT-Sim reproducer](../conv-halo-capacity/README.md#independent-reproducer). The 2×2 cases isolate the mismatch with two height or width slices, unit dilation and no padding. The 5×5 cases cover 8, 9, 17 and 25 channels. The six passing controls retained their block dimensions, including the single-slice, row-major and tile-aligned cases.

### Single-image TT-Sim

With this fix alone, the [one-hot test](tt-metal/tests/test_conv_halo_single.py) passed both CPU autograd checks and both native TT-NN checks on Blackhole TT-Sim `8cad2b0c`. The 55×55 case went from 6,493 mismatches to **0/7,744**; the 3×3 control and input readbacks remained exact. Both use BF16, HiFi4, FP32 accumulation, dilation four, automatic DRAM height slicing and zero absolute and relative tolerance. The native test bypasses TT-MLIR.

### Reproduction

Use the [host build and slow-dispatch mock setup](../conv-padding-order/README.md#regression-setup) with `-Ittnn/cpp/ttnn/operations/conv -Wno-c++11-narrowing` added. The standalone test includes `prepare_conv2d_weights.cpp` for access to its private configuration function. Put the tested tree's `ttnn/cpp` first on the include path. `packing --reproduce` checks the historical failure on `7abf5547`; `packing` requires correct block sizes and exact replay.

For the device check, use a private copy of the reference TT-Metal build with 08 applied once. In the matching TT-XLA CI image, rebuild `ttnn/_ttnncpp.so` with Ninja in `build_Release`. Put `build_Release/ttnn` before `build_Release/lib` on `LD_LIBRARY_PATH` to load the rebuilt library (tested SHA-256 prefix `2f874825c571`). With the Blackhole simulator environment and TT-NN Python bindings active, run `TEST_TTNN_HALO=1 python -m pytest -q test_conv_halo_single.py`.

## Performance

On aligned TT-XLA, packing alone retained 49 calls while reducing packed rows from 96,800 to 24,640 and peak live bytes from 47,408,176 to 47,190,400. Cycle cost is unknown; **low risk** from changed weight storage and L1 use.

**Isolated cost unmeasured · low estimated risk.** The change adds no dispatches in the source. For the tested 64-output BF16 matrix, packed data occupies 12,390,400 → 3,153,920 bytes, calculated from the host shapes. This is the size of one packed matrix. The [timed layer with halo splitting](../conv-halo-capacity/README.md#performance) still reached the same tracked live peak as the halo-only run. Its absolute cost covers both fixes. No independent device timing or traffic measurement is available.

## Limitations

The one-hot test uses `math_approx_mode=false`; the [passing layer check](../conv-halo-capacity/README.md#combined-layer-verification) used `true` and both fixes. The [full AlexNet check](../conv-halo-capacity/README.md#full-alexnet-backward) confirmed the packed dimensions but failed strict gradient checks. Other sharding schemes remain unverified. [TT-MLIR 10](../conv-halo-capacity/README.md) separately handles cross-image capacity on supported geometries.

## Upstream status

Retire when upstream sizes prepared weights consistently with the sliced activation layout and passes the operator and gradient checks.
