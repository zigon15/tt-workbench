# Precision patches

Native arithmetic remains the default. These [opt-in sets](../README.md)
change arithmetic or accumulation order. They can increase temporary memory
and device time. Single-step gradient checks do not establish convergence.

| Set | Purpose | Measured impact |
|---|---|---|
| [training-forward](training-forward/README.md) | Match CPU forward rounding | Better gradient agreement in combination; untimed |
| [ordered-gradients](ordered-gradients/README.md) | Order native backward reductions | Device results pending |
| [wide-forward](wide-forward/README.md) | Extend ordered sums to larger convolutions | Unmeasured |

| Set | Scope |
|---|---|
| `sdpa-precision` | After [sdpa-config](../candidates/sdpa-config/README.md), allow `--sdpa-precision hifi2-bf16` or `hifi4-bf16` for streaming SDPA only. Omit to inherit the shared precision. |
