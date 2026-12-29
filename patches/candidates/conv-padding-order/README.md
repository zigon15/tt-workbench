# Conv2d padding order

The [TT-MLIR candidate](tt-mlir/01-preserve-conv-padding.patch) preserves
TTNN's `[top,bottom,left,right]` order in Conv2d constraint, runtime-cost,
weight and bias preparation queries. `Conv2dOpConversionPattern` already
converts TTIR's `[top,left,bottom,right]`. The flatbuffer runtime passes
that result directly to TT-NN. Reapplying `reorderPool2dPadding` makes
the compiler model a different convolution when bottom and left differ.

The shared Conv1d preparation path now supplies `[0,0,left,right]`.
Two-value Conv2d padding, pooling, transposed convolution and runtime
arithmetic are unchanged. [Reference stack](../../../revisions.lock),
no optional dependencies.

In `ba0caf44:alexnet` backward, TTIR `%110` has `[2,2,1,1]`. TTNN `%173`
has `[2,1,2,1]`, which yields 11×11. Reordering again models 12×10.
Both exceed the [halo capacity](../conv-halo-capacity/README.md) for
the affected geometry. This patch alone cannot resolve that failure.

**Verification:** The patch includes `OpModelTest.Conv2dPaddingOrder`
with asymmetric and symmetric inputs. The asymmetric case distinguishes
31×64 from 33×62 even after tiling. Existing asymmetric Conv1d tests
cover the shared preparation path. Only `git apply --check` has passed.
Layout choices, numerical results, timing, fallbacks and peak memory are
unmeasured. Retire when upstream models the same geometry as the runtime.
