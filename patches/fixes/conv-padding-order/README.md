# Conv2d padding order

**Standard · TT-XLA and TT-Crank.** Keep compiler memory estimates and runtime convolution geometry consistent.

## Problem

`Conv2dOpConversionPattern` already converts TTIR's `[top,left,bottom,right]`. The flatbuffer runtime passes that result directly to TT-NN. Reapplying `reorderPool2dPadding` makes the compiler model a different convolution when bottom and left differ.

In `ba0caf44:alexnet` backward:

| Stage | Padding | Output |
|---|---|---|
| TTIR `%110` · top, left, bottom, right | `[2,2,1,1]` | 11×11 |
| TTNN `%173` · top, bottom, left, right | `[2,1,2,1]` | 11×11 |
| Old query · bottom and left exchanged again | `[2,2,1,1]` | 12×10 |

Both geometries exceed the halo capacity. [TT-MLIR 10](../conv-halo-capacity/README.md) handles the cross-image overflow separately.

## Solution

The [reference](../../archive/fixes/conv-padding-order/tt-mlir/09-conv-padding-order.patch) and [aligned](tt-mlir/09-conv-padding-order.patch) diffs pass TTNN padding directly to constraint, runtime-cost, weight and bias preparation queries. Shared Conv1d preparation supplies `[0,0,left,right]`. Two-value Conv2d padding, pooling, transposed convolution and runtime arithmetic are unchanged.

## Validation

### Reference operator

On TT-MLIR `b6dd78e0`, `OpModelTest.Conv2dPaddingOrder` failed before the change (64 output tile rows instead of 62) and passed afterwards. The [TT-NN runtime check](tt-mlir/tests/test_conv_padding.cpp) confirmed 31×64 vs 33×62 and both symmetric controls. The padding-only Blackhole mock still rejected the three-image gradient at 98,960 pages.

The [mock build](#regression-setup) passed four weight/bias preparation cases on both builds. Both also passed the constraint checks in two Conv1d (including asymmetric preparation), two Conv2d and eight pooling cases. All 12 tests failed their subsequent runtime queries on both builds: `Not supported for slow dispatch`. Runtime costs are **inconclusive**. The fast-dispatch mock control crashed in `assemble_device_commands` in `Conv2dTests/OpModelConv2dParam.Conv2d/0`.

### Reference layer

`f094aa0a` → `584f1115`, reference Diagnostics level 2, ResNet-18 stride-2 convolution 2×128×8×8, one cold minimal step, BF16 native backward, HiFi4/FP32. Both emitted `[1,0,1,0]` for the gradient, passed strict CPU checks and matched exactly on all three tensors. Both had 37 dispatches and zero fallbacks. Peak host RSS was 1.13 → 1.11 GiB of 8 GiB reserved. Device timing was off.

### Aligned validation

With only the regression added to `ed855b9814c7`, the asymmetric query returned 64 tile rows instead of 62. With the fix (tree `609932acb390`) all five Blackhole mock tests passed, including the four weight and bias preparation controls that also passed before the change. The TT-NN host oracle confirmed both orders and both symmetric controls.

Experiment snapshot `06425f1523ef`, aligned TT-XLA Diagnostics, Blackhole TT-Sim v1.10.8, `resnet18_transition_conv` 2×128×8×8, seed 7, BF16, HiFi4/FP32, one cold native backward step, one worker, no timing or NoC. The backward TTIR convolution uses `[1,1,0,0]`, lowered to `[1,0,1,0]`.

Level 2 control `0356c756` (build `b3e18466ae22`) passed forward, then stopped on the [nine-row request for an eight-row grid](../../archive/fixes/shard-grid/README.md#why-the-transition-block-needs-two-grids). Both `weight.grad` and `x.grad` are missing. Host RSS was 0.87/8 GiB at failure. With only the padding fix, `88ccbdd4` (build `2e5b8ba874b7`, series `7e4e7b6c7013`) selected a 9×8 grid for the 1152×256 weight-gradient result. All three tensors passed strict CPU checks. Output, weight-gradient and input-gradient relative L2 were 0.449%, 0.319% and 0.500%. Weight-gradient cosine was 0.999995. `tt-profile compare` found identical forward outputs. Model, fixture, CPU hashes and profiles matched. No fallbacks or source changes.

Both recovered gradients matched the passing level 1 control `a9ffb2ba` exactly on the same fixture. Across levels the forward output differed by at most 0.03125, within tolerance. At level 1, `a9ffb2ba` → `4a20911c` used the same builds with op validation enabled and memory layout analysis off. Both passed strict checks with identical outputs and gradients, no fallbacks and no source changes. All three convolution configurations on each build used HiFi4/FP32.

## Performance

Aligned level 2 recorded 37 dispatches, 204,601,160 B tracked peak live memory and 1.12/8 GiB peak host RSS with the fix. The failed control prevents a speed comparison. Both level 1 runs recorded 37 dispatches, 144,011,308 B tracked peak live memory and 1.05/8 GiB peak host RSS. **Aligned timing unmeasured · low risk.** The helper adds no runtime operations. Corrected sizes can change layout selection and L1 estimates.

Reference `c3ddfec2` → `0bf5a01f`, builds `4dd05fa2ba63` → `1e3fa8e672bc`, same layer and precision, one worker, one warm-up and three measured steps without NoC.

| Metric | Control | Fixed |
|---|---:|---:|
| Median device-step cycles | 736,448 | 736,448 |
| Summed dispatch cycles | 595,729 | 595,729 |
| Timed calls / kernels / fallbacks | 36 of 36 / 84 / 0 | 36 of 36 / 84 / 0 |
| Tracked peak live bytes | 204,627,432 | 204,627,432 |
| Peak host RSS / reserved GiB | 3.64 / 8 | 3.62 / 8 |

All 12 tensors matched exactly; parameter gradient cosine was 0.999997 against CPU. [Standard verification](../../../docs/operator-results.md#startup-and-convolution-candidate-checks) matched the same median and tensors.

## Limitations

The aligned layer recovered without the general shard-grid guard; other reshard queries can still overflow. Slow-dispatch mocks cannot measure kernel runtime.

## Upstream status

Retire when upstream models the same geometry as the runtime.

## Regression setup

Use disposable copies of the reference compiler tree in its TT-XLA CI image. Apply just the test hunks for the control. For `TestOpModelLib`, enable `TTMLIR_ENABLE_TESTS` in the TT-MLIR build. Set `TT_METAL_RUNTIME_ROOT` to TT-Metal, `TT_METAL_MOCK_CLUSTER_DESC_PATH` to its `tt_metal/third_party/umd/tests/cluster_descriptor_examples/blackhole_P150.yaml` and `TT_METAL_SLOW_DISPATCH_MODE=1`. Only constraint queries work in this mode.

Compile the host check with Clang C++20 and `SPDLOG_FMT_EXTERNAL`. From TT-Metal include `build_Release/include`, its `metalium-thirdparty` and `tracy` subdirectories, and `ttnn/cpp`. Link `-l:_ttnncpp.so -ltt_metal -ltt_stl -lfmt` with `build_Release/lib` on the link and runtime library paths.
