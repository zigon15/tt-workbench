# Layout safety candidates

These patches target the pinned Blackhole stack. They stay opt-in pending
matched device validation. The [reproducers](../../../benchmarks/campaigns/layout-safety-validation.json)
use native backward, BF16, HiFi4 and FP32 accumulation, with one full-trace
step to exercise the failures. They also include the residual guard and its
32×32 inference check. Run from a bootstrapped Workbench checkout:

```bash
uv run tt-profile campaign validate benchmarks/campaigns/layout-safety-validation.json
uv run tt-profile campaign run benchmarks/campaigns/layout-safety-validation.json --background
uv run tt-profile leaderboard --campaign ID --include-excluded
uv run tt-profile compilation ID
```

## Evidence and proposed changes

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

The subsequent `SingletonDeviceContext` assertion during teardown and Tracy
waiting in its crash handler can mask the original error. See `logs/worker.log`
and saved `logs/native-*.txt` in the original captures. A successful compile
still requires independent checks of outputs, native gradients, fallbacks,
timing coverage and memory. Preserve the original failures for comparison.

## Validation

Campaign `134a4dda` used build `c662770ce4bc` with both candidates. The saved
AlexNet inference and training forward graphs and ResNet-18 backward graph
compiled. The readback regression failed on the standard compiler and passed
on the patched compiler alongside existing layout tests. The separate TT-NN
device and C++ mock test targets remain unverified. TT-Sim results for one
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

AlexNet training reached a separate first-layer weight gradient convolution
with a dilated 55×55 kernel. Buffer 1 needed 98,528 pages; TT-Metal limits
it to 65,535. The compiler found no legal fallback. Its failed capture cannot
establish the peak RAM of a complete training step. Keep both sets opt-in
until matched checks pass.
