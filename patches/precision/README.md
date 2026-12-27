# Optional precision patches

These sets change arithmetic to improve numerical agreement with a reference.
They can increase device time and temporary memory. They remain opt-in.
`--precision` selects the tensor dtype independently.

| Set | Scope | Requires |
|---|---|---|
| [training-forward](training-forward/README.md) | Ordered FP32 convolution accumulation, BatchNorm statistics and residual rounding for BF16 training. | — |
| [ordered-gradients](ordered-gradients/README.md) | Ordered reductions in native backward. | `training-forward` first |
| [wide-forward](wide-forward/README.md) | Larger batch-one convolutions and classifier products. | `training-forward` first |

From a clean [TT-Sim checkout](../../docs/reference.md#blackhole-simulator-and-tt-xla):

```sh
uv run tt-profile patches
uv run tt-profile suite --models resnet18 --backend ttsim --precision bfloat16 \
  --backward native --workers 1 --candidate bf16-roundtrip \
  --precision-patch training-forward --precision-patch ordered-gradients
```

Repeat flags in application order. In Trace Explorer use **New run → Optional
patches**. The [BF16 cast guard](../candidates/bf16-roundtrip/README.md) is a
separate candidate. Older pinned `training-forward` snapshots include it;
new local selections must request it explicitly to reproduce that combination.

Compare against a matched run without precision patches. Check strict tensor
agreement, gradient quality, fallbacks, device span, timing coverage and
memory before recommending a set. The [native gradient campaign](../../benchmarks/campaigns/native-gradient-validation.json)
provides separate controls. Historical diagnostic captures lack device timings.
