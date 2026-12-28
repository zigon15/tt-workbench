# Layout safety candidates

The [reproducers](../../../benchmarks/campaigns/layout-safety-validation.json)
include [TT-MLIR 05](../../fixes/tt-mlir/README.md#tt-mlir-05) through the
reference build, BF16, HiFi4, FP32 accumulation and one full-trace
step. Training uses native backward.

**Performance:** No valid isolated gain. [With the residual guard](#validation),
three workloads passed, three failed gradient checks and AlexNet backward
failed to compile.

## Failure cases

The original paired campaign `4a01ddf8` used builds `13eb08a01dd0`
and `af8a65a7097f` (guard only). Both hit failures at level 2:

- **AlexNet inference and training.** TT-MLIR tested a linear layout in
  TT-NN before device validation. `create_simple_matmul_program_config`
  divided `(Mt - 1)` by `min(per_core_M, Mt)` with `Mt = 0`. Saved stacks show
  `div %ecx` at offset 1861 with a zero divisor. Replaying the inference
  TTIR also produced SIGFPE. [Reject zero M or N tile counts](tt-metal/01-reject-empty-matmul-tiles.patch)
  so the op model can discard the candidate. The test exercises invalid
  row-major inputs and valid tiled inputs with the same logical dimensions.
- **Tiny, residual and encoder-decoder CNN training.** Before reading a
  weight-gradient operand back to the host, TT-MLIR emitted `ttnn.to_layout`
  on height-sharded L1 data. TT-NN built a tiled layout from the row-major
  output shard (32×8 or 32×16). [Deshard before untilizing](tt-mlir/01-untilize-readback.patch)
  through interleaved DRAM for these unaligned host transfers. FileCheck
  covers both widths and an aligned control. This adds a device copy.
  The standard residual CNN worker exited 139 before leaving a trace; only
  the guarded run established the 32×16 failure for that model.
- **ResNet-18 native backward, 64×64.** Replaying the backward TTIR traced
  the exception to `addL1InterleavedFallbacks` → `validateReshard` →
  `ToMemoryConfigOp` → `convertToTensorSpec`. The candidate required nine
  rows on an eight-row grid. `TensorSpec` threw before the op-model query
  could return an error. [Use Metal's existing grid check](tt-mlir/02-reject-overflowing-grid.patch)
  to reject it first. The mock-device test checks both rejection and recovery.

Teardown assertions and Tracy stalls can mask the original error.
Check `logs/worker.log` and `logs/native-*.txt` in the original captures.

## Validation

Campaign `134a4dda` used build `c662770ce4bc` with both candidates. The saved
AlexNet inference and training forward graphs and ResNet-18 backward graph
compiled. The readback regression failed on the standard compiler and passed
on the patched compiler alongside existing layout tests. Rechecked with
the default compiler descriptor: widths 8 and 16 failed on the control
and passed with the guard; the aligned control passed on both.

On Blackhole TT-Sim both cases in `test_matmul_rejects_incomplete_output_tiles`
raised SIGFPE on the standard build. The patched build rejected the invalid
layouts and computed both tiled variants correctly. With only the grid guard
reverted, `OpModelLibMockDeviceBase.RejectReshardWithTooFewRows` threw on
nine shards over eight rows. The guarded mock rejected the candidate and
accepted the next legal layout. These checks isolate the three failures;
they do not establish a training speedup.

TT-Sim results for one
step with no warm-up, seed 7 and no recorded XLA fallbacks:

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

AlexNet hit a [separate filter limit](../large-filter-gradient/README.md).
Its failed capture gives a partial RAM peak. Retire each guard when upstream
passes its regressions and the corresponding matched workloads without it.

**Reference recheck:** [Campaign `af62136e`](../../../docs/optimisations.md#resnet-18-correctness-iteration-cost)
compared guard-only `dcc79f30` with `909a1640` after TT-MLIR 04. With the
same model and fixture hashes, the guards cleared all five training crashes.
Residual CNN passed. ResNet-18, Tiny CNN and encoder-decoder still failed
strict checks with the gradient metrics above. AlexNet reached the same
98,528-page filter failure. No measured peak exceeded its reservation.

## Assessment by guard

| Guard | Evidence and limitation |
|---|---|
| Empty matmul tiles | Both TT-NN regressions and AlexNet inference passed. Strongest case for separate promotion. The full workload used the combined build, and later backward failed on a different operation. |
| Readback | Widths 8 and 16 passed FileCheck, and aligned transfers stayed unchanged. Residual CNN passed all four tensor checks. Tiny CNN and encoder-decoder still fail gradients. The extra DRAM copy has no isolated timing. |
| Grid overflow | The isolated mock demonstrates safe rejection and recovery. ResNet-18 now completes backward but misses strict gradient limits. The failed control has no usable gradient comparison. |

Keep the combined set opt-in. These operator checks establish the failure
mechanisms; they cannot attribute the remaining numerical errors to any one guard.
