# Candidate correctness fixes

Use `--candidate SET` in an [isolated build](../README.md#isolated-builds).
These fixes target the [reference pins](../../revisions.lock) unless marked
aligned. Each guide links the reproducer and removal criteria.

| Set | Problem | Validation and performance |
|---|---|---|
| [aligned-batchnorm](aligned-batchnorm/README.md) | Shared statistics and double variance correction | 20/20 checks passed; untimed |
| [aligned-cnn](aligned-cnn/README.md) | Reference CNN fixes on newer pins | Three convolution fixes isolated; untimed |
| [residual-guard](residual-guard/README.md) | Dynamic shortcut mistaken for bias | Isolated regression passed; 0.34% fewer cycles at 32×32 level 1 |
| [layout-safety](layout-safety/README.md#assessment-by-guard) | Invalid tile counts, grids and readback | Three focused checks passed; mixed workload results |
| [large-filter-gradient](large-filter-gradient/README.md) | AlexNet exceeds the buffer page limit | Inference unchanged; training failed checks |
| [bf16-roundtrip](bf16-roundtrip/README.md) | Cast folding drops BF16 rounding | Exact diagnostic outputs and gradients; ResNet-18 unchanged |
| [reduction-shards](reduction-shards/README.md) | Bias gradients lose remote tiles | Classifier passed; 14/18 operator checks, four reshape errors |

No upstream issues are known for the large filter, BF16 rounding or
reduction reproducers. Use [matched validation](../../benchmarks/README.md#campaigns)
on affected workloads and follow the [patch decision rules](../../AGENTS.md#patch-decisions).
Keep candidates opt-in until the user approves a change.
