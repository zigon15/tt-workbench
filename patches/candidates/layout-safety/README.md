# Layout safety candidates

These patches target the pinned Blackhole stack. They stay opt-in pending
matched device validation. The [reproducers](../../../investigation/layout-safety-validation.json)
use native backward, BF16, HiFi4 and FP32 accumulation, with one full-trace
step to exercise the failures. They also include the residual guard and its
32×32 inference check. Run from a bootstrapped Workbench checkout:

```bash
uv run tt-profile campaign validate investigation/layout-safety-validation.json
uv run tt-profile campaign run investigation/layout-safety-validation.json --background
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
