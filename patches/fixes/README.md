# Standard bug fixes

Both standard and patched reference builds include these fixes. The
[aligned stack audit](../../docs/stack-alignment.md#fix-audit) lists exceptions.
[Candidate fixes](../candidates/README.md) are opt-in. Each series records
the available regression and performance evidence.

| Repository | Fixes in application order |
|---|---|
| [TT-MLIR](tt-mlir/README.md) | [01 Scatter order](tt-mlir/README.md#tt-mlir-01), [02 Convolution accumulation](tt-mlir/README.md#tt-mlir-02), [03 BatchNorm buffers](tt-mlir/README.md#tt-mlir-03), [04 SDPA precision](tt-mlir/README.md#tt-mlir-04), [05 Dynamic residuals](tt-mlir/README.md#tt-mlir-05), [06 BF16 rounding](tt-mlir/README.md#tt-mlir-06) |
| [TT-Metal](tt-metal/README.md) | [01 Reader sizing](tt-metal/README.md#tt-metal-01), [02 Block count](tt-metal/README.md#tt-metal-02), [03 FP32 partials](tt-metal/README.md#tt-metal-03), [04 Pooling ties](tt-metal/README.md#tt-metal-04), [05 Mean rounding](tt-metal/README.md#tt-metal-05), [06 Matmul tile counts](tt-metal/README.md#tt-metal-06) |
| [PyTorch/XLA](pytorch-xla/README.md) | 01 Running variance in source builds |
| [TT-XLA](tt-xla/README.md) | 01 Running variance with the pinned wheel |

## Reproducing and retiring fixes

[Bootstrap](../../docs/setup.md#bootstrap) starts from [revisions.lock](../../revisions.lock)
and applies `patches/fixes/<GitHub repository name>/NN-description.patch` in
order from `01`, without gaps or repeated numbers. For example, `pytorch-xla/`
targets `output/upstream/pytorch/xla/`. It checks the complete series in a
temporary Git index before updating that checkout.

Each patch includes its regression. Run it on the locked and corrected
trees. For MLIR, run the file's `RUN` lines with `ttmlir-opt` and `FileCheck`.
Use the component's test environment and affected architecture for device tests.
Related upstream reports can use different reproducers.

On a pin change, recommend removal only when the replacement passes its
regression and affected workloads without the patch. After
[user approval](../../AGENTS.md#patch-decisions), remove the fix and renumber
the series in dependency order. Verify offline and rerun bootstrap. Retain previous
[capture records](../../docs/optimisations.md).

## BatchNorm and upgrades

For `N` values per channel, PyTorch multiplies only the new batch's variance
by `N / (N - 1)` before blending it into `running_var`. The saved inverse
standard deviation for backward must use population variance.

Check the StableHLO contract after [TT-Metal #55440](https://github.com/tenstorrent/tt-metal/pull/55440)
and [TT-MLIR #9395](https://github.com/tenstorrent/tt-mlir/issues/9395).
Recommend removing the [wheel workaround](tt-xla/README.md) once the installed wheel
returns the correct running variance. See the [aligned BatchNorm reproducer](../candidates/aligned-batchnorm/README.md)
for double correction and shared buffers on newer revisions.
