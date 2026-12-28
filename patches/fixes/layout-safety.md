# Historical layout safety checks

The [combined reproducers](../../benchmarks/campaigns/layout-safety-validation.json)
now use standard [TT-MLIR 07](tt-mlir/07-sharded-readback/README.md),
[TT-MLIR 08](tt-mlir/08-shard-grid/README.md) and
[TT-Metal 06](tt-metal/06-matmul-tiles/README.md).
Historical runs used `layout-safety` and the residual guard.
Use [saved snapshots](../README.md#saved-selections) to reproduce those builds.

**Performance:** No valid isolated gain. [With the residual guard](#validation),
three workloads passed, three failed gradient checks and AlexNet backward
failed to compile.

## Validation

Campaign `4a01ddf8` reproduced the level 2 failures on standard `13eb08a01dd0`
and residual-only `af8a65a7097f`. Teardown assertions and Tracy stalls can
mask the original error; see `logs/worker.log` and `logs/native-*.txt`.
Campaign `134a4dda`, build `c662770ce4bc`, compiled the saved AlexNet forward
graphs and ResNet-18 backward graph. Blackhole TT-Sim, one cold full-trace
step, seed 7, BF16, HiFi4, FP32 accumulation, native backward, no XLA fallbacks:

| Workload | Result | Parameter cosine / norm ratio | Timed dispatches | Peak RSS / reserved GiB |
|---|---|---|---|---|
| ResNet-18 32×32 inference | Pass | — | 78/78 | 4.07 / 5 |
| ResNet-18 64×64 training | Mismatch | 0.89458 / 0.98901 | 2,951/2,952 | 21.95 / 31.96 |
| Tiny CNN 8×8 training | Mismatch | 0.99948 / 0.99861 | 58/58 | 3.70 / 3 |
| Encoder-decoder CNN 32×32 training | Mismatch | 0.99988 / 0.99952 | 214/215 | 4.38 / 3 |
| Residual CNN 16×16 training | Pass | 0.99999 / 0.99961 | 70/70 | 3.78 / 3 |
| AlexNet 224×224 inference | Pass | — | 46/46 | 5.06 / 9 |
| AlexNet 224×224 training | Backward compile failure | Unavailable | Forward 78/78 | 6.48 / 30.40 |

The small CNN graphs now deshard before untilizing. Tiny CNN's first weight
gradient exceeded the relative L2 limit (4.65% vs 4%). Encoder-decoder CNN
failed elementwise checks for `encoder.0.weight.grad` and `encoder.2.weight.grad`.
ResNet-18 input gradient relative L2 was 49.04%. All three small CNN training
captures exceeded their 3 GiB reservations.

AlexNet hit a [separate filter limit](../archive/candidates/large-filter-gradient/README.md).
Its failed capture gives a partial RAM peak. Retire each guard when upstream
passes its regressions and the corresponding matched workloads without it.

**Reference recheck:** [Campaign `af62136e`](../../docs/optimisations.md#resnet-18-correctness-iteration-cost)
compared guard-only `dcc79f30` with `909a1640` after TT-MLIR 04. With the
same model and fixture hashes, the guards cleared all five training crashes.
Residual CNN passed. ResNet-18, Tiny CNN and encoder-decoder still failed
strict checks with the gradient metrics above. AlexNet reached the same
98,528-page filter failure. No measured peak exceeded its reservation.

The combined runs cannot attribute the remaining errors to an individual guard.
