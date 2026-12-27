# Candidate correctness fixes

These sets address compiler or runtime failures under investigation. Bootstrap
applies only [validated fixes](../fixes/README.md). Workbench applies candidates
and [performance experiments](../performance/README.md) in the requested order
to an isolated build. Only select trusted patches.

| Set | Scope |
|---|---|
| [residual-guard](residual-guard/tt-mlir/01-preserve-dynamic-residuals.patch) | Keep input-dependent 1×1 residual additions out of bias preparation. Includes [eight regression cases](residual-guard/tt-mlir/02-test-dynamic-residuals.patch). |
| [layout-safety](layout-safety/README.md) | Reject zero-tile matmul and overflowing shard grids, and deshard unaligned gradients before readback. |
| [large-filter-gradient](large-filter-gradient/README.md) | Lower the oversized AlexNet filter-gradient convolution to a packed matrix multiplication in TT-MLIR. |
| [training-forward](training-forward/README.md) | Test ordered FP32 convolution sums and explicit BF16 rounding in training while preserving native backward. |
| [reduction-shards](reduction-shards/README.md) | Use the generic height reduction when input and output width shards own different tiles. |
| [ordered-gradients](ordered-gradients/README.md) | Test ordered native convolution and classifier gradient reductions after `training-forward`. |
| [wide-forward](wide-forward/README.md) | Extend `training-forward` to larger batch-one convolution and classifier shapes. |

After [TT-Sim setup](../../docs/profile-capture.md#choose-a-workload):

```sh
uv run tt-profile patches
uv run tt-profile suite --config benchmarks/presets/resnet18-inference.json \
  --candidate residual-guard --conv-multiply-fusion
```

Use the [paired validation campaigns](../../benchmarks/README.md#validate-the-residual-guard)
for correctness decisions. Keep each set in `<set>/<repo>/NN-description.patch`
with tests. Names must be unique across both optional libraries. The original
`p2-residual-guard` ID remains valid for cached builds and saved presets.
After matched validation, promote the tested diff and regressions together
to `patches/fixes/`, retire the candidate and verify the new standard build.
