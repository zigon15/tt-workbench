# p4-l1-residency · Ineffective on the tested workload

## Problem

Redistributing a residual tensor between cores adds network traffic. A layout that maximises cores for one operation can make the next operation pay for another redistribution.

## Solution

The [TT-MLIR placement preference](tt-mlir/01-preserve-sharded-edges.patch) favoured compatible L1 shards across convolutions, residual additions and ReLUs. It ranked a continuous path through local memory ahead of a candidate that required redistribution before comparing core counts.

## Validation

The evidence covers one inference shape. It does not establish which reshards were eliminated or whether other grids would benefit.

## Performance

[ResNet-18 64×64 inference](../../../../docs/optimisations.md#workbench-optimisations) matched the control at 378,086 cycles. The result covers this workload only.

## Retirement decision

Keep native layout selection. Revisit if dispatch traces show avoidable reshards on edges where both operations support the same layout.
