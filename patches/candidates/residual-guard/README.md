# Dynamic residual additions

TT-MLIR `c282803f8` accepts a batch-one 1×1 skip connection in `ConvAddBias`
because it has the same shape as a bias. Native folding at level 2 exposes
the case on ResNet-18 32×32. Converting the shortcut for bias preparation
fails the 32×32 tile check with physical shards of 1×64. Level 1 uses an
interleaved layout and can still prepare a dynamic bias without crashing.

The [guard](tt-mlir/01-preserve-dynamic-residuals.patch) uses the compiler's
constant/parameter argument metadata only when the shapes coincide. Untagged
inputs conservatively keep the add. The pinned frontend exposes Conv + scale
folding but no switch for this narrower check.

The [FileCheck cases](tt-mlir/02-test-dynamic-residuals.patch) exercise
projected and reversed shortcuts, a mixed dependency with an existing bias,
ConvTranspose2D, Conv3D, constants, parameter expressions and inference
BatchNorm. Five dynamic cases failed on the standard compiler and all eight
passed on the guard-only build, along with five existing fusion files.
After TT-MLIR 04, rechecking the same cases on standard `6c3c4335`
and guard-only `c133f7b8` reproduced the five failures and all eight
passes respectively. The [layout regressions](../layout-safety/README.md#validation)
also reproduce without this guard, independently of dynamic bias folding.

**Performance:** [ResNet-18 32×32 inference](../../../docs/optimisations.md#isolated-residual-guard)
at level 1 fell from 358,083 to 356,864 cycles (0.34%). CPU relative L2
rose from 1.131% to 1.158%. Level 2 now runs, but the failed control gives
no speed comparison. Both levels were unchanged at 64×64 and 224×224.
Broader testing exposed [other failures](../layout-safety/README.md).
In the [correctness campaign](../../../benchmarks/campaigns/cnn-correctness.json)
`af62136e`, standard `197fe174` and guard `dcc79f30` both passed ResNet-18
32×32 inference (308,509 → 308,457 cycles) and reproduced the same five training
failures: a grid overflow, three unaligned readbacks and an AlexNet SIGFPE.
This isolates those failures from the guard. The one-step captures used
device timing without NoC, so compare them separately from full traces.

Retire the guard when upstream handles the dynamic path and preserves
constant fusion across the affected operations. [TT-MLIR #3912](https://github.com/tenstorrent/tt-mlir/issues/3912)
and [TT-Metal #24510](https://github.com/tenstorrent/tt-metal/issues/24510)
report related alignment errors with different shard shapes.
