# p4-l1-residency · Ineffective on the tested workload

The [TT-MLIR placement preference](tt-mlir/01-preserve-sharded-edges.patch)
favoured compatible L1 shards across convolutions, residual additions and
ReLUs to reduce resharding.

**Performance:** [ResNet-18 64×64 inference](../../../../docs/optimisations.md#workbench-optimisations)
matched the control at 378,086 cycles. The result covers this workload only.

**Replacement:** Keep native layout selection. Revisit if dispatch traces
show avoidable reshards on edges where both operations support the same layout.
