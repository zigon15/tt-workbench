# Candidate correctness fixes

Use `--candidate SET` in an [isolated build](../README.md#isolated-builds).
These fixes target the [reference pins](../../revisions.lock) unless marked
aligned. Each guide links the reproducer and removal criteria.

| Set | Problem | Validation and performance |
|---|---|---|
| [aligned-conv-blocks](aligned-conv-blocks/README.md) | Asymmetric reduction count | Four packed and unpacked projection cases passed |
| [aligned-batch-mean](aligned-batch-mean/README.md) | BF16 midpoint rounding | Pre-existing input-gradient mismatch; two-layer diagnostic −4.86% cycles |
| [large-filter-gradient](large-filter-gradient/README.md) | AlexNet exceeds the buffer page limit | Shape-specific; inference unchanged and training failed checks |

See the [aligned CNN application order and historical manifest](aligned-cnn/README.md)
and [individual decisions](../../docs/stack-alignment.md#aligned-candidate-decisions).
No upstream issue is known for the large filter reproducer.
Use [matched validation](../../benchmarks/README.md#campaigns)
on affected workloads and follow the [patch decision rules](../../AGENTS.md#patch-decisions).
Keep candidates opt-in until the user approves a change.
