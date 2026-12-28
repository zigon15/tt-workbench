# Candidate correctness fixes

Use `--candidate SET` in an [isolated build](../README.md#isolated-builds).
These fixes target the [reference pins](../../revisions.lock) unless marked
aligned. Each guide links the reproducer and removal criteria.

| Set | Problem | Validation and performance |
|---|---|---|
| [aligned-batchnorm](aligned-batchnorm/README.md) | Shared statistics and double variance correction | 20/20 checks passed; untimed |
| [aligned-cnn](aligned-cnn/README.md) | Reference CNN fixes on newer pins | Three convolution fixes isolated; untimed |
| [large-filter-gradient](large-filter-gradient/README.md) | AlexNet exceeds the buffer page limit | Inference unchanged; training failed checks |

No upstream issue is known for the large filter reproducer.
Use [matched validation](../../benchmarks/README.md#campaigns)
on affected workloads and follow the [patch decision rules](../../AGENTS.md#patch-decisions).
Keep candidates opt-in until the user approves a change.
