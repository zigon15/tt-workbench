# Standard bug fixes

One component library supplies both TT-XLA builds. The [manifest](series.json)
pins the exact order and SHA-256 of each selection: 21 reference entries
and 13 aligned. [TT-Crank](../../docs/crank.md#build-and-run) consumes all
12 aligned backend entries in the same order, excluding the XLA wheel adapter.
See the [compatibility audit](../../docs/stack-alignment.md#fix-audit)
and [aligned verification](../../docs/optimisations.md#aligned-standard-verification).
[Candidate fixes](../candidates/README.md) are opt-in.

| Repository | Coverage |
|---|---|
| [TT-MLIR](tt-mlir/README.md) | Lowering, fusion, precision, saved statistics, shard layouts, Conv2d padding and halo capacity |
| [TT-Metal](tt-metal/README.md) | Convolution readers, partial sums and packing, pooling, BatchNorm, matmul validation and sharded reductions |
| [PyTorch/XLA](pytorch-xla/README.md) | Running variance in source builds |
| [TT-XLA](tt-xla/README.md) | Running variance with the pinned wheel and Tracy startup ordering |

See [sliced convolution verification](../../docs/optimisations.md#sliced-convolution-verification),
[startup and padding checks](../../docs/optimisations.md#startup-and-convolution-candidate-checks),
[combined shard checks](../../docs/optimisations.md#combined-shard-promotion-evidence)
and [historical layout results](layout-safety.md).

## Reproducing and retiring fixes

[Bootstrap](../../docs/setup.md#bootstrap) reads the same manifest as the CLI
and Trace Explorer. It checks each repository's selected series against the
[reference](../../revisions.lock) or [aligned](../../revisions.aligned.lock)
pin in a temporary Git index before updating that checkout. Reference entries
are contiguous from `01` per repository. Aligned entries retain their original
IDs and dependency order, including repeated numbers with different names.

Store `NN-description.patch` and `README.md` together under
`patches/fixes/<repo>/NN-description/`. Use the GitHub repository name:
`pytorch-xla/` targets `output/upstream/pytorch/xla/`. Keep standalone
regressions in `<repo>/tests/`. The catalogue and `fixes.json` use
`<repo>/NN-description.patch` as the stable ID. Shared entries use the same
file. When hashes differ, the aligned series reads `NN-description.aligned.patch`
beside it. This preserves the tested bytes of [mean rounding](tt-metal/05-batch-mean/README.md)
and the [three backend ports](../../docs/stack-alignment.md#backend-ports).
Candidate snapshots retain their own bytes and order.

Each guide links its regression, embedded in the patch or supplied here
for standalone checks. Run it on the locked and corrected
trees. For MLIR, run the file's `RUN` lines with `ttmlir-opt` and `FileCheck`.
Use the component's test environment and affected architecture for device tests.
Related upstream reports can use different reproducers.

On a pin change, recommend removal only when the replacement passes its
regression and affected workloads without the patch. After
[user approval](../../AGENTS.md#patch-decisions), update the affected selections
in dependency order. Verify offline and rerun bootstrap. Retain previous
[capture records](../../docs/optimisations.md).

## BatchNorm and upgrades

For `N` values per channel, PyTorch multiplies only the new batch's variance
by `N / (N - 1)` before blending it into `running_var`. The saved inverse
standard deviation for backward must use population variance.

Check the StableHLO contract after [TT-Metal #55440](https://github.com/tenstorrent/tt-metal/pull/55440)
and [TT-MLIR #9395](https://github.com/tenstorrent/tt-mlir/issues/9395).
Recommend removing the [wheel workaround](tt-xla/01-batch-norm-wheel/README.md) once the installed wheel
returns the correct running variance. See the [aligned BatchNorm reproducer](tt-mlir/04-save-population-variance/README.md)
for double correction and shared buffers on newer revisions.
