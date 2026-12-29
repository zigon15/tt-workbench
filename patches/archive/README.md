# Retired patch experiments

These sets are excluded from new CLI and Trace Explorer selections. Each
linked README records the original idea, outcome, replacement and conditions
for revisiting it. Timed results use Blackhole TT-Sim device-step cycles.
See the [patch lifecycle](../README.md#lifecycle) for the decision process.

| Set | Decision | Evidence |
|---|---|---|
| [aligned-cnn](candidates/aligned-cnn/README.md) | Split into individual fixes | Historical eight-file selection; the combined block introduced two new mask errors. |
| [aligned-conv-fp32](candidates/aligned-conv-fp32/README.md) | Regression | Two new ResNet-18 block mask errors. Untimed. |
| [aligned-conv-partials](candidates/aligned-conv-partials/README.md) | Regression | Five new mask errors. Projection training +0.074% cycles. |
| [large-filter-gradient](candidates/large-filter-gradient/README.md) | Shape-specific; accuracy inconclusive | Avoided the page limit for one exact geometry. AlexNet training failed strict checks; inference unchanged. |
| [p2-bn-fold](performance/p2-bn-fold/README.md) | Superseded | Native folding matched ResNet-18 inference at 64×64 and 224×224. |
| [p3-activation-fusion](performance/p3-activation-fusion/README.md) | Superseded | `compiler-controls` exposes the same pass as a switch. |
| [p4-l1-residency](performance/p4-l1-residency/README.md) | Ineffective on tested workload | ResNet-18 64×64 inference unchanged at 378,086 cycles. |
| [p5-compact-gradients](performance/p5-compact-gradients/README.md) | Inconclusive | Both builds failed gradient checks and missed backward timings. |
| [p6-split-k](performance/p6-split-k/README.md) | Regression | ResNet-18 32×32 inference took 1.4% more cycles. |
| [sdpa-precision](precision/sdpa-precision/README.md) | No consistent gain | Lower precision saved no cycles in the full Transformer traces. |

Retired sets keep their original category, name and patch bytes. Names and
aliases remain reserved across all categories. Use a [saved suite snapshot](../README.md#saved-selections)
for reproduction. A preset with only a retired name cannot recover the
exact build. Use a distinct name for a revised experiment and link its history.

This archive records source experiments. [Capture retention](../../AGENTS.md#run-retention)
is independent.
