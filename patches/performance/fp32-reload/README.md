# Full-precision convolution reload

[TT-Metal](tt-metal/01-reload.patch) reloads the last bias-free partial at
full precision for eligible multi-block Blackhole convolutions, including
L1 accumulation. This extends the [standard partial-sum fix](../../fixes/tt-metal/README.md#tt-metal-03).

**Performance:** No isolated timing or accuracy result recorded.
