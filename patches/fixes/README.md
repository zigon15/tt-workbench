# Standard bug fixes

Each directory contains one fix, its repository patches and a shared guide. The [manifest](series.json) pins the order and SHA-256 of each file. Reference TT-XLA uses 19 sets (21 entries), aligned TT-XLA 32 (36 entries) and [TT-Crank](../../docs/crank.md#build-and-run) the same aligned backend without the XLA wheel adapter, 31 sets (35 entries). See the [compatibility audit](../../docs/stack-alignment.md#fix-audit) and [aligned verification](../../docs/operator-results.md#aligned-standard-verification). [Candidate fixes](../candidates/README.md) are opt-in.

| Scope | Fixes |
|---|---|
| All stacks | [Scatter ordering](scatter/README.md), [BatchNorm buffers](batch-norm/README.md), [mean rounding](batch-mean/README.md), [BF16 rounding](bf16-roundtrip/README.md), [pool ties](pool-ties/README.md), [SDPA precision](sdpa-config/README.md), [reduction routing](reduction-shards/README.md) |
| All stacks · convolution | [Reader sizing](conv-reader/README.md), [block counting and projection regression](conv-blocks/README.md), [padding order](conv-padding-order/README.md) |
| TT-XLA | [Running variance](batch-norm-running-var/README.md) |
| All stacks · layout and slicing | [Empty matmul tiles](matmul-tiles/README.md), [readback](sharded-readback/README.md), [halo capacity](conv-halo-capacity/README.md), [sliced weight packing](conv-sliced-weight-packing/README.md) |
| Reference | [Tracy startup](tracy-env-init/README.md), [residual guard](residual-guard/README.md), [shard grid](shard-grid/README.md), [FP32 convolution accumulation and partial sums](conv-fp32/README.md) |
| Aligned TT-XLA and TT-Crank | [Saved BatchNorm statistics](save-population-variance/README.md), [transpose fixes](#aligned-transpose-fixes), [scatter output rows](crank-scatter-row/README.md) |
| Aligned TT-MLIR | [Cast truncation](crank-cast-truncation/README.md), [transposed convolution queries](crank-transpose-compute/README.md) |
| Crank frontend in aligned TT-MLIR | [Scalar results](crank-scalar-results/README.md), [spatial indexing](crank-spatial-index/README.md), [pool indices](crank-pool-indices/README.md), [Conv2d backward](crank-conv-backward/README.md), [erf](crank-erf/README.md), [training BatchNorm](crank-batch-norm/README.md), [mock mesh logging](crank-mock-mesh/README.md) |

See [sliced convolution verification](../../docs/operator-results.md#sliced-convolution-verification), [startup and padding checks](../../docs/operator-results.md#startup-and-convolution-candidate-checks), [combined shard checks](../../docs/operator-results.md#combined-shard-promotion-evidence) and [historical layout results](layout-safety.md).

## Aligned transpose fixes

1. [Matmul shard ownership](matmul-transpose-shards/README.md) · TT-Metal
2. [Transpose-convolution weight dtype](conv-transpose-weight-dtype/README.md) · TT-Metal
3. [Transpose-convolution shard consistency](conv-transpose-shard-consistency/README.md) · TT-Metal and TT-MLIR
4. [Reuse transpose A](matmul-reuse-transpose-a/README.md) · TT-Metal
5. [Reuse transpose B](matmul-reuse-transpose-b/README.md) · TT-Metal
6. [Multicast transpose B](matmul-mcast-transpose-b/README.md) · TT-Metal

See the [layer checks](../../docs/operator-results.md#transpose-layout-checks) and [reader regressions and training results](../../docs/operator-results.md#sharded-matmul-readers).

## Reproducing and retiring fixes

[Bootstrap](../../docs/setup.md#bootstrap) reads the same manifest as the CLI and Trace Explorer. It checks each repository's selected series against the [reference](../../revisions.lock) or [aligned](../../revisions.aligned.lock) pin in a temporary Git index before updating that checkout. Reference entries are contiguous from `01` per repository. Aligned entries retain their original IDs and dependency order, including repeated numbers with different names.

Keep one `<set>/README.md` and put each patch in `<set>/<repo>/`. `pytorch-xla/` targets `output/upstream/pytorch/xla/`. Keep standalone regressions in `<set>/<repo>/tests/`. The catalogue and `fixes.json` use `<repo>/NN-description.patch` as the stable ID, unique across sets. Group files by fix without reordering the manifest. Shared entries use the same file. When hashes differ, the aligned series reads `NN-description.aligned.patch` beside it. This preserves the tested bytes of [mean rounding](batch-mean/README.md) and the [three backend ports](../../docs/stack-alignment.md#backend-ports). Candidate snapshots retain their own bytes and order.

Each guide links its regression, embedded in the patch or supplied here for standalone checks. Run it on the locked and corrected trees. For MLIR, run the file's `RUN` lines with `ttmlir-opt` and `FileCheck`. Use the component's test environment and affected architecture for device tests. Related upstream reports can use different reproducers.

On a pin change, recommend removal only when the replacement passes its regression and affected workloads without the patch. After [user approval](../../AGENTS.md#patch-decisions), update the affected selections in dependency order. Verify offline and rerun bootstrap. Retain previous [capture records](../../docs/optimisations.md).

## BatchNorm and upgrades

For `N` values per channel, PyTorch multiplies only the new batch's variance by `N / (N - 1)` before blending it into `running_var`. The saved inverse standard deviation for backward must use population variance.

Check the StableHLO contract after [TT-Metal #55440](https://github.com/tenstorrent/tt-metal/pull/55440) and [TT-MLIR #9395](https://github.com/tenstorrent/tt-mlir/issues/9395). Recommend removing the [wheel workaround](batch-norm-running-var/README.md) once the installed wheel returns the correct running variance. See the [aligned BatchNorm reproducer](save-population-variance/README.md) for double correction and shared buffers on newer revisions.
