# TT-MLIR 09 · Conv2d padding order

**Standard · [reference TT-XLA](../../../../revisions.lock).** Keep compiler
memory estimates and runtime convolution geometry consistent.

## Problem

`Conv2dOpConversionPattern` already
converts TTIR's `[top,left,bottom,right]`. The flatbuffer runtime passes
that result directly to TT-NN. Reapplying `reorderPool2dPadding` makes
the compiler model a different convolution when bottom and left differ.

In `ba0caf44:alexnet` backward:

| Stage | Padding | Output |
|---|---|---|
| TTIR `%110` · top, left, bottom, right | `[2,2,1,1]` | 11×11 |
| TTNN `%173` · top, bottom, left, right | `[2,1,2,1]` | 11×11 |
| Old query · bottom and left exchanged again | `[2,2,1,1]` | 12×10 |

Both exceed the [halo capacity](../../../candidates/conv-halo-capacity/README.md) for
the affected geometry. This patch alone cannot resolve that failure.

## Solution

The [fix](09-conv-padding-order.patch) passes TTNN padding directly to
constraint, runtime-cost, weight and bias preparation queries. Shared
Conv1d preparation supplies `[0,0,left,right]`. Two-value Conv2d padding,
pooling, transposed convolution and runtime arithmetic are unchanged.

## Validation

### Operator

On TT-MLIR `b6dd78e0`, `OpModelTest.Conv2dPaddingOrder`
failed before the change (64 output tile rows instead of 62) and passed
afterwards. The [TT-NN runtime check](../../test_conv_padding.cpp) confirmed
31×64 vs 33×62 and both symmetric controls. The padding-only Blackhole
mock still rejected the three-image gradient at 98,960 pages.

The [mock build](#regression-setup) passed four weight/bias preparation
cases on both builds. Both also passed the constraint checks in two Conv1d
(including asymmetric preparation), two Conv2d and eight pooling cases.
All 12 tests failed their subsequent runtime queries on both builds:
`Not supported for slow dispatch`. Runtime costs are **inconclusive**.
The fast-dispatch mock control crashed in `assemble_device_commands` in
`Conv2dTests/OpModelConv2dParam.Conv2d/0`.

### Layer

`f094aa0a` → `584f1115`, reference Diagnostics
level 2, ResNet-18 stride-2 convolution 2×128×8×8, one cold minimal step,
BF16 native backward, HiFi4/FP32. Both emitted `[1,0,1,0]` for the
gradient, passed strict CPU checks and matched exactly on all three
tensors. Both had 37 dispatches and zero fallbacks. Peak host RSS was
1.13 → 1.11 GiB of 8 GiB reserved. Device timing was off.

## Performance

`c3ddfec2` → `0bf5a01f`, builds `4dd05fa2ba63`
→ `1e3fa8e672bc`, same layer and precision, one worker, one warm-up and
three measured steps without NoC.

| Metric | Control | Fixed |
|---|---:|---:|
| Median device-step cycles | 736,448 | 736,448 |
| Summed dispatch cycles | 595,729 | 595,729 |
| Timed calls / kernels / fallbacks | 36 of 36 / 84 / 0 | 36 of 36 / 84 / 0 |
| Tracked peak live bytes | 204,627,432 | 204,627,432 |
| Peak host RSS / reserved GiB | 3.64 / 8 | 3.62 / 8 |

All 12 tensors matched exactly; parameter gradient cosine was 0.999997
against CPU. [Standard verification](../../../../docs/optimisations.md#startup-and-convolution-candidate-checks)
matched the same median and tensors.

## Upstream status

Retire when upstream models the same geometry as the runtime.

## Regression setup

Use disposable copies of the reference compiler tree in its TT-XLA CI
image. Apply just the test hunks for the control. For `TestOpModelLib`,
enable `TTMLIR_ENABLE_TESTS` in the TT-MLIR build. Set `TT_METAL_RUNTIME_ROOT`
to TT-Metal, `TT_METAL_MOCK_CLUSTER_DESC_PATH` to its
`tt_metal/third_party/umd/tests/cluster_descriptor_examples/blackhole_P150.yaml`
and `TT_METAL_SLOW_DISPATCH_MODE=1`. Only constraint queries work in this mode.

Compile the host check with Clang C++20 and `SPDLOG_FMT_EXTERNAL`.
From TT-Metal include `build_Release/include`, its `metalium-thirdparty`
and `tracy` subdirectories, and `ttnn/cpp`. Link `-l:_ttnncpp.so
-ltt_metal -ltt_stl -lfmt` with `build_Release/lib` on the link and
runtime library paths.
