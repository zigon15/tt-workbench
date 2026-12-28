# Precision patches

Native arithmetic remains the default. These [opt-in sets](../README.md)
change arithmetic or accumulation order. They can increase temporary memory
and device time. Single-step gradient checks do not establish convergence.

| Set | Purpose | Measured impact |
|---|---|---|
| [training-forward](training-forward/README.md) | Match CPU forward rounding | Better gradient agreement in combination; untimed |
| [ordered-gradients](ordered-gradients/README.md) | Order native backward reductions | Device results pending |
| [wide-forward](wide-forward/README.md) | Extend ordered sums to larger convolutions | Unmeasured |

The [retired streaming attention experiment](../archive/precision/sdpa-precision/README.md)
remains reproducible from saved suite snapshots.
