# Optional precision patches

These sets change accumulation order or arithmetic to improve agreement with
the pinned CPU kernels. They can increase device time and temporary memory.
Native arithmetic remains the default.

| Set | Scope |
|---|---|
| `sdpa-precision` | After [sdpa-config](../candidates/sdpa-config/README.md), allow `--sdpa-precision hifi2-bf16` or `hifi4-bf16` for streaming SDPA only. Omit to inherit the shared precision. |
| [training-forward](training-forward/README.md) | Ordered FP32 convolution sums, BatchNorm statistics and residual rounding |
| [ordered-gradients](ordered-gradients/README.md) | Ordered reductions in native backward |
| [wide-forward](wide-forward/README.md) | Larger batch-one convolutions and classifier products |

Select `--precision-patch training-forward` before either extension.
The [BF16 cast guard](../candidates/bf16-roundtrip/README.md) is independent.
See [historical selections](../README.md#saved-selections).

The [native gradient campaign](../../benchmarks/campaigns/native-gradient-validation.json)
uses unprobed BF16 steps with timing and no detailed NoC. Compare strict
checks, gradient quality, fallbacks, device span, timing coverage and RAM
against matched controls. Device cost and convergence remain unverified.
