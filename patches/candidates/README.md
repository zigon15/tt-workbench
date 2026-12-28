# Candidate correctness fixes

Use `--candidate SET` in an [isolated build](../README.md#isolated-builds).
These fixes target the [reference pins](../../revisions.lock) unless marked
aligned. Each guide links the reproducer and removal criteria.

| Set | Problem | Validation and performance |
|---|---|---|
| [aligned-conv-fp32](aligned-conv-fp32/README.md) | Convolution accumulation | Two new block mask errors |
| [aligned-conv-reader](aligned-conv-reader/README.md) | Narrow reader indices | Recovered 4×4 projection; 2×2 unchanged |
| [aligned-conv-blocks](aligned-conv-blocks/README.md) | Asymmetric reduction count | Operator passed; layer packing off |
| [aligned-conv-partials](aligned-conv-partials/README.md) | Partial-sum reload | Projection passed; five new block mask errors |
| [aligned-batch-mean](aligned-batch-mean/README.md) | BF16 midpoint rounding | Layer output and parameter gradients pass; input gradient fails |
| [large-filter-gradient](large-filter-gradient/README.md) | AlexNet exceeds the buffer page limit | Inference unchanged; training failed checks |

See the [aligned CNN application order and historical manifest](aligned-cnn/README.md)
and [individual decisions](../../docs/stack-alignment.md#aligned-candidate-decisions).
No upstream issue is known for the large filter reproducer.
Use [matched validation](../../benchmarks/README.md#campaigns)
on affected workloads and follow the [patch decision rules](../../AGENTS.md#patch-decisions).
Keep candidates opt-in until the user approves a change.
