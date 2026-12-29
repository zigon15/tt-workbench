# Tracy startup environment

The [TT-XLA candidate](tt-xla/01-initialize-before-pjrt.patch) sets
`XLA_STABLEHLO_COMPILE=1` before registering the PJRT shutdown hook and
avoids rewriting an existing `1`. It preserves the required override of
other values. [Reference stack](../../../revisions.lock), no optional dependencies.

In `ba0caf44:encoder_decoder_cnn`, the worker exited 139 before the first
step. The kernel logged `Tracy Symbol Wo[603471]` at 21:56:31 UTC on
28 December 2026. In the reference image `fdb6189becb6` (glibc 2.39),
`libc.so.6+0x48806` is `getenv+0x56`, reading an invalid entry at `0x200`.
The hook loads PJRT via `ctypes.CDLL`. The linked Tracy 0.13.3 symbol
thread reads `TRACY_SYMBOL_OFFLINE_RESOLVE` during `InitCallstack()`.
The observed ordering permits a race. The exact lookup and concurrent
writer at the crash remain unconfirmed. Other environment writers and
plugins loaded before `TTPlugin` are outside this fix.

**Verification:** The patch includes `tests/pjrt/test_tt_plugin_startup.py`
for absent, disabled and enabled flags and repeated initialization.
The [import check](../check_tracy_startup.py) observes Python writes in a
fresh TT-XLA interpreter with `PJRT_DEVICE=TT`, without requesting a device.
Neither check establishes a crash rate. The reference patch passes
`git apply --check` only. Startup reliability, numerical checks, timing,
fallbacks and peak memory are unmeasured. Retire when upstream guarantees
the same ordering or the flag is no longer required.
