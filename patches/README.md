# Upstream patches

With Python 3.9+ and Git 2.43+, run from the Workbench root:

```sh
python3 scripts/bootstrap.py
python3 scripts/bootstrap.py --check
```

Bootstrap starts from [revisions.lock](../revisions.lock) and applies
`patches/<GitHub repository name>/*.patch` in filename order. For example,
`pytorch-xla/` targets `output/upstream/pytorch/xla/`. It checks the complete
series in a temporary Git index before updating that checkout. The resulting
local commit keeps the checkout clean for profiling. `--check` verifies the
same tree offline. No manual `git apply` step is needed.

[Performance experiments](performance/README.md) are opt-in suite settings.
Bootstrap skips them. Keep them separate until the affected models have
passed correctness and performance validation.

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

## BatchNorm and upgrades

PyTorch normalizes using population variance and updates `running_var` with
sample variance. For `N` values per channel, multiply only the new batch's
variance by `N / (N - 1)` before blending it with the previous running value.
The saved inverse standard deviation for backward must use population variance.

The [default build](../docs/reference.md#ubuntu-2404-source-build) installs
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
