# Conv2d padding order

The [standard TT-MLIR fix](09-conv-padding-order.patch), tested as `conv-padding-order`, preserves
TTNN's `[top,bottom,left,right]` order in Conv2d constraint, runtime-cost,
weight and bias preparation queries. `Conv2dOpConversionPattern` already
converts TTIR's `[top,left,bottom,right]`. The flatbuffer runtime passes
that result directly to TT-NN. Reapplying `reorderPool2dPadding` makes
the compiler model a different convolution when bottom and left differ.

The shared Conv1d preparation path now supplies `[0,0,left,right]`.
Two-value Conv2d padding, pooling, transposed convolution and runtime
arithmetic are unchanged. [Reference stack](../../../../revisions.lock) only,
no optional dependencies.

In `ba0caf44:alexnet` backward, TTIR `%110` has `[2,2,1,1]`. TTNN `%173`
has `[2,1,2,1]`, which yields 11×11. Reordering again models 12×10.
Both exceed the [halo capacity](../../../candidates/conv-halo-capacity/README.md) for
the affected geometry. This patch alone cannot resolve that failure.

**Operator verification:** On TT-MLIR `b6dd78e0`, `OpModelTest.Conv2dPaddingOrder`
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

**Layer verification:** `f094aa0a` → `584f1115`, reference Diagnostics
level 2, ResNet-18 stride-2 convolution 2×128×8×8, one cold minimal step,
BF16 native backward, HiFi4/FP32. Both emitted `[1,0,1,0]` for the
gradient, passed strict CPU checks and matched exactly on all three
tensors. Both had 37 dispatches and zero fallbacks. Peak host RSS was
1.13 → 1.11 GiB of 8 GiB reserved. Device timing was off.

**Timed confirmation:** `c3ddfec2` → `0bf5a01f`, builds `4dd05fa2ba63`
→ `1e3fa8e672bc`, same layer and precision, one worker, one warm-up and
three measured steps without NoC. Both recorded 736,448 median device
span cycles and 595,729 summed dispatch cycles per step, all 36 calls
timed, 84 kernels and no fallbacks. Tracked peak live memory was
204,627,432 B on both. Peak host RSS was 3.64 → 3.62 GiB of 8 GiB.
All 12 tensors matched exactly; parameter gradient cosine was 0.999997
against CPU. No performance change on this layer.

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
