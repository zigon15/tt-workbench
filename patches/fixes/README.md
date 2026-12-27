# Standard build correctness fixes

With Python 3.9+ and Git 2.43+, run from the Workbench root:

```sh
python3 scripts/bootstrap.py
python3 scripts/bootstrap.py --check
```

Bootstrap starts from [revisions.lock](../../revisions.lock) and applies
`patches/fixes/<GitHub repository name>/NN-description.patch` in order,
starting at `01` with no gaps or repeated numbers. For example,
`pytorch-xla/` targets `output/upstream/pytorch/xla/`. It checks the complete
series in a temporary Git index before updating that checkout. The resulting
local commit keeps the checkout clean for profiling. `--check` verifies the
same tree offline. No manual `git apply` step is needed.

These fixes apply to both standard and patched builds. `--no-patches` clears
[candidate fixes](../candidates/README.md) and [performance experiments](../performance/README.md). Each fix includes
regression coverage. The links below give the patch and associated upstream
context; related reports can have different reproducers.

| Patch | Purpose | Upstream tracking |
|---|---|---|
| [TT-MLIR 01](tt-mlir/01-scatter.patch) | Align flattened scatter updates with expanded indices in upsampling backward. | Related: [#8570](https://github.com/tenstorrent/tt-mlir/issues/8570) |
| [TT-MLIR 02](tt-mlir/02-conv-fp32.patch) | Request L1 accumulation for BF16 convolutions with FP32 destinations, respecting explicit settings. | [TT-Metal #61792](https://github.com/tenstorrent/tt-metal/issues/61792) |
| [TT-MLIR 03](tt-mlir/03-batch-norm.patch) | Isolate shared statistics before in-place updates by different BatchNorm layers. | Related: [#8561](https://github.com/tenstorrent/tt-mlir/issues/8561) |
| [TT-Metal 01](tt-metal/01-conv-reader.patch) | Budget reader block headers and disjoint segments for narrow convolution outputs. | [#63941](https://github.com/tenstorrent/tt-metal/issues/63941) |
| [TT-Metal 02](tt-metal/02-conv-blocks.patch) | Count reduction blocks once when selecting the partial-sum format. | [#57353, item 1](https://github.com/tenstorrent/tt-metal/issues/57353) |
| [TT-Metal 03](tt-metal/03-conv-partials.patch) | Preserve FP32 partials when L1 permits, including two-block reductions. Depends on 02. | Adapted from [PR #61794](https://github.com/tenstorrent/tt-metal/pull/61794) |
| [TT-Metal 04](tt-metal/04-pool-ties.patch) | Return the first tied maximum in row-major order on Blackhole. | Related: [PR #70989](https://github.com/tenstorrent/tt-metal/pull/70989) |
| [TT-Metal 05](tt-metal/05-batch-mean.patch) | Round 1×1 training BatchNorm means to nearest even on Blackhole. | Related: [#70123](https://github.com/tenstorrent/tt-metal/issues/70123) |
| [PyTorch/XLA 01](pytorch-xla/01-batch-norm-running-var.patch) | Correct the variance used to update `running_var` in source builds. | [Pinned lowering](https://github.com/pytorch/xla/blob/ed8a445/torch_xla/csrc/tensor_methods.cpp#L2400-L2405) |
| [TT-XLA 01](tt-xla/01-batch-norm-wheel.patch) | Apply the same correction to compiled training with the pinned PyTorch/XLA wheel. | Wheel revision `ed8a445` |

## Reproducing and retiring fixes

Use the test added by each patch on the locked revision and the corrected
tree. For MLIR, run the file's `RUN` lines with `ttmlir-opt` and `FileCheck`.
For component tests, use the target repository's test environment. Check
device-dependent cases on the affected architecture.

| Fix | Regression case and condition for removal |
|---|---|
| TT-MLIR 01 | `scatter_op.mlir`: leading, interleaved and trailing update windows must flatten in index order. |
| TT-MLIR 02 | `conv2d_packer_l1_acc_tristate.mlir`: default L1 accumulation for FP32 destinations must preserve an explicit override. |
| TT-MLIR 03 | `batch_norm_training_test.mlir`: layers sharing initial statistics must retain independent backward state. |
| TT-Metal 01 | `test_conv_discontinuous_reader_indices`: narrow outputs must fit the complete reader index stream. |
| TT-Metal 02 | `test_block_sharded_asymmetric_channels`: the partial format must agree with the reduction block count. |
| TT-Metal 03 | `test_two_block_partial_cancellation` and `test_width_sharded_partial_cancellation`: preserve precision where L1 permits; review together with 02. |
| TT-Metal 04 | `test_maxpool_first_maximum`: tied maxima must select the first index for 3, 5 and 7 wide Blackhole kernels. |
| TT-Metal 05 | `test_batch_norm_spatial_singleton_midpoints`: singleton BF16 means must round to nearest even on Blackhole. |
| PyTorch/XLA 01 | `test_eager.py::test_batch_norm_running_variance`: verify the source build's running statistics against PyTorch. |
| TT-XLA 01 | `test_batch_norm_running_variance`: verify both compiler paths against the installed wheel, including gradients. |

On a pin change remove a fix only when the replacement passes its regression
case without the patch and the affected workloads still pass. Renumber the
remaining series, verify it offline and retain the previous capture records.
See [measured results and limitations](../../docs/optimisations.md).

## Candidate: dynamic residual additions

TT-MLIR `c282803f8` accepts a batch-one 1×1 skip connection in `ConvAddBias`
because it has the same shape as a bias. Native folding at level 2 exposes
the case on ResNet-18 32×32. Converting the shortcut for bias preparation
fails the 32×32 tile check with physical shards of 1×64. Level 1 uses an
interleaved layout and can still prepare a dynamic bias without crashing.

The [candidate guard](../candidates/residual-guard/tt-mlir/01-preserve-dynamic-residuals.patch)
uses the compiler's constant/parameter argument metadata only when the
shapes coincide. Untagged inputs conservatively keep the add. The pinned
frontend exposes Conv + scale folding but no switch for this narrower check.

The [FileCheck cases](../candidates/residual-guard/tt-mlir/02-test-dynamic-residuals.patch)
exercise projected and reversed shortcuts, a mixed dependency with an
existing bias, ConvTranspose2D, Conv3D, constants, parameter expressions
and inference BatchNorm. Five dynamic cases failed on the standard compiler
and all eight passed on the guard-only build, along with five existing fusion
files. [Matched validation](../../docs/optimisations.md#isolated-residual-guard)
passed ResNet-18 inference but exposed [other failures](../candidates/layout-safety/README.md).
Keep the guard opt-in until the affected workloads pass.
Retire it when upstream handles the dynamic path and preserves constant
fusion across the affected operations. [TT-MLIR #3912](https://github.com/tenstorrent/tt-mlir/issues/3912)
and [TT-Metal #24510](https://github.com/tenstorrent/tt-metal/issues/24510)
report related alignment errors with different shard shapes.

## Candidate: large dilated filter gradient

The [large-filter-gradient candidate](../candidates/large-filter-gradient/README.md)
targets the batch-one AlexNet 224×224 backward graph on TT-MLIR `c282803f8`
with TT-Metal `d04395ed8`. The isolated layout fixes expose a native
weight-gradient convolution that exceeds the circular buffer page limit.
The standard TTNN decomposition retains that operation and fails the new
FileCheck as expected. Its CPU fallback control passes. The window indexing
and contraction pass a separate [CPU test](../../tests/test_large_filter_gradient.py).
In [campaign `04a2a544`](../candidates/large-filter-gradient/README.md#validation-results)
both compiler tests passed and AlexNet completed native backward. Gradient
mismatches and dropped profiler markers still block promotion.
No upstream issue is known for this reproducer.
Retire the candidate once the unmodified lowering passes both the geometry
and matched native-gradient checks on a supported stack.

## Candidate: training forward precision

On TT-XLA `9570c9b72` and TT-MLIR `c282803f8`, the
[training-forward candidate](../candidates/training-forward/README.md)
targets changed BF16 activation masks. The standard compiler erases a
lossy FP32 → BF16 → FP32 conversion in TTIR and TTNN, failing the isolated
regression. Its contribution to the original errors is unconfirmed.
The candidate also tests a training-only convolution and BatchNorm lowering.
[Matched native training](../candidates/training-forward/README.md#results)
passed on three small CNNs. ResNet-18 failed nine elementwise gradient
checks. No upstream issue is known for these cases.
Retire the rewrite once the native operations pass, and review the cast
guard independently when the upstream canonicalizers preserve narrowing.

## Candidate: mismatched reduction shards

On TT-Metal `d04395ed8`, the local height reduction can write to the
wrong cores when the output is width-sharded differently from the input.
The [reproducer and TT-NN regression](../candidates/reduction-shards/README.md)
cover AlexNet's final bias gradient and orientation changes. Use the generic
reader/writer for incompatible shards. Device validation is pending; no
upstream issue is known for this case. Retire the guard once upstream routes
the same cases correctly without it.

## Candidates: ordered gradients and wide forward

On the same pins, [ordered-gradients](../candidates/ordered-gradients/README.md)
tests the remaining nine strict ResNet-18 failures after `training-forward`.
[Wide forward](../candidates/wide-forward/README.md) extends the experiment to
AlexNet. Both require `training-forward` first. The standard TT-MLIR compiler
failed all three new ordered-contraction rewrite cases as expected; the
batch-one control passed. Verify both changes in the
[matched campaign](../../benchmarks/campaigns/native-gradient-validation.json)
before considering promotion. Their cost and sensitivity to the CPU kernel
limit reuse. No upstream issues are known for these specific cases. Retire
each when the native path passes independently.

## BatchNorm and upgrades

PyTorch normalizes using population variance and updates `running_var` with
sample variance. For `N` values per channel, multiply only the new batch's
variance by `N / (N - 1)` before blending it with the previous running value.
The saved inverse standard deviation for backward must use population variance.

The [default build](../../docs/reference.md#ubuntu-2404-source-build) installs
a binary PyTorch/XLA wheel. The TT-XLA patch handles its functional BatchNorm
calls in both compiler modes. It checks the wheel's exact Git revision to
avoid double correction on a new source build. It does not change eager calls
outside the TT compiler. Building PyTorch/XLA from the patched checkout applies
the native fix instead.

When updating a pin or wheel, check the affected regression tests before
dropping a patch. For BatchNorm, also check the StableHLO variance contract
after [TT-Metal #55440](https://github.com/tenstorrent/tt-metal/pull/55440)
and [TT-MLIR #9395](https://github.com/tenstorrent/tt-mlir/issues/9395).
Remove the wheel workaround once the installed wheel returns the correct
running variance. Keep dependent patches ordered and rerun bootstrap.
