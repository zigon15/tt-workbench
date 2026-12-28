# Candidate correctness fixes

Use `--candidate SET` to test a proposed fix in an [isolated build](../README.md#isolated-builds).

| Set | Scope |
|---|---|
| [sdpa-config](sdpa-config/README.md) | Propagate compute settings through fused attention validation and execution. |
| [aligned-batchnorm](aligned-batchnorm/README.md) | Separate saved population statistics from running variance and isolate writable buffers on aligned TT-XLA. |
| [aligned-cnn](aligned-cnn/README.md) | Test reference CNN corrections on aligned TT-XLA, including ported FP32 convolution partials. |
| [residual-guard](../fixes/README.md#candidate-dynamic-residual-additions) | Keep input-dependent 1×1 residual additions out of bias preparation. |
| [layout-safety](layout-safety/README.md) | Reject empty matmul tiles and overflowing grids; deshard unaligned gradient readback. |
| [large-filter-gradient](large-filter-gradient/README.md) | Lower oversized AlexNet filter gradients to a packed matrix multiplication. |
| [bf16-roundtrip](bf16-roundtrip/README.md) | Preserve explicit FP32 → BF16 → FP32 rounding in TTIR and TTNN. |
| [reduction-shards](reduction-shards/README.md) | Route height reductions across mismatched width shards. |

After [matched validation](../../benchmarks/README.md#campaigns) passes on
affected workloads, move the fix and regressions together to [fixes](../fixes/README.md),
remove the candidate copy and verify the new standard build.
