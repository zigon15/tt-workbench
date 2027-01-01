# Tracy startup environment

**Historical · reference TT-XLA.** Finish plugin environment setup before Tracy starts its symbol thread.

## Problem

Registering the shutdown hook loads the PJRT library. Its background thread can read the process environment while Python is still changing it. A concurrent change can invalidate the entry the thread is reading.

### Crash evidence

In `ba0caf44:encoder_decoder_cnn`, the worker exited 139 before the first step. The kernel logged `Tracy Symbol Wo[603471]` at 21:56:31 UTC on 28 December 2026. In the reference image `fdb6189becb6` (glibc 2.39), `libc.so.6+0x48806` is `getenv+0x56`, reading an invalid entry at `0x200`. The hook loads PJRT via `ctypes.CDLL`. The linked Tracy 0.13.3 symbol thread reads `TRACY_SYMBOL_OFFLINE_RESOLVE` during `InitCallstack()`. The observed ordering permits a race. The exact lookup and concurrent writer at the crash remain unconfirmed. Other environment writers and plugins loaded before `TTPlugin` are outside this fix.

## Solution

The [startup fix](tt-xla/02-tracy-env-init.patch) sets `XLA_STABLEHLO_COMPILE=1` before registering the shutdown hook. A missing or conflicting value is overridden; an existing `1` needs no write.

## Performance

**Untimed · negligible device risk.** Only host import order changes. Both encoder-decoder runs completed 215 dispatches with zero fallbacks. Tracked peak live memory stayed at 28,885,020 B. Peak host RSS rose from 0.93 to 0.95 GiB out of 5 GiB reserved.

## Validation

On `450c5159`, all three flag cases (absent, `0`, `1`) failed both ordering checks before the fix and passed after it. Run the included `tests/pjrt/test_tt_plugin_startup.py` with `pytest -p torch_xla` to load the plugin through Torch/XLA first. This covers repeated setup. The [fresh import check](tt-xla/tests/check_tracy_startup.py) with `PJRT_DEVICE=TT` observed one late StableHLO write in each control and no late Python environment writes after the fix. It does not initialise a device.

**Pre-existing mismatch:** `bf865822` → `3dab35e0`, builds `4dd05fa2ba63` → `113107d8a3fd`. Encoder-decoder CNN 32×32, reference TT-XLA Performance level 2, native BF16 backward, HiFi4/FP32, one worker, one cold minimal step. Both completed Tracy capture and shutdown. `tt-profile compare` found all eight tensors identical. Strict CPU failures persisted unchanged on `encoder.0.weight.grad` (7) and `encoder.2.weight.grad` (47). The [standard build](../../../../docs/operator-results.md#startup-and-convolution-candidate-checks) reproduced the same tensors.

## Limitations

The original intermittent crash did not recur in the control. The evidence supports the ordering change only; it cannot establish a crash rate.

## Retirement decision

The original launcher used Tracy 0.13.3. Reassess only if a fresh import with the current plugin and Tracy 0.14.1 reproduces the startup failure.

## Upstream status

Retire when upstream guarantees the same ordering or removes the flag.
