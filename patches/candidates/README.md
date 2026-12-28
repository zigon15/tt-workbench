# Candidate correctness fixes

Use `--candidate SET` in an [isolated build](../README.md#isolated-builds).
These fixes target the [reference pins](../../revisions.lock) unless marked
aligned. Each guide links the reproducer and removal criteria.

| Set | Problem | Validation and performance |
|---|---|---|
| [aligned-batchnorm](aligned-batchnorm/README.md) | Shared statistics and double variance correction | 20/20 checks; isolated layer −1.08% cycles |
| [aligned-bn-buffers](aligned-bn-buffers/README.md) | Shared writable statistics | Lowering passed; included in `aligned-batchnorm` |
| [aligned-scatter](aligned-scatter/README.md) | Scatter update ordering | Exact upsampling gradient; control failed |
| [aligned-conv-fp32](aligned-conv-fp32/README.md) | Convolution accumulation | Eight configuration files passed |
| [aligned-conv-reader](aligned-conv-reader/README.md) | Narrow reader indices | Both widths passed; projection unchanged |
| [aligned-conv-blocks](aligned-conv-blocks/README.md) | Asymmetric reduction count | Exact with reader sizing |
| [aligned-conv-partials](aligned-conv-partials/README.md) | Partial-sum reload | Cancellation and live L1 checks passed after block counting |
| [aligned-pool-ties](aligned-pool-ties/README.md) | First maximum on ties | Three widths and native backward passed; control failed |
| [aligned-batch-mean](aligned-batch-mean/README.md) | BF16 midpoint rounding | Singleton and variance checks passed |
| [large-filter-gradient](large-filter-gradient/README.md) | AlexNet exceeds the buffer page limit | Inference unchanged; training failed checks |

See the [aligned CNN application order and historical manifest](aligned-cnn/README.md)
and [individual decisions](../../docs/stack-alignment.md#aligned-candidate-decisions).
No upstream issue is known for the large filter reproducer.
Use [matched validation](../../benchmarks/README.md#campaigns)
on affected workloads and follow the [patch decision rules](../../AGENTS.md#patch-decisions).
Keep candidates opt-in until the user approves a change.
