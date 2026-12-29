# Data residency tracing

Opt-in TT-Metal instrumentation for Blackhole TT-XLA full diagnostics.
Combine `--candidate memory-occupancy --candidate data-residency` to
capture reservations, bank address ranges, NoC addresses and local circular
buffer events on the same build.

## Problem

Ordinary NoC records omit addresses. Transfer size alone cannot distinguish
an overwrite from a new region. A buffer reservation does not establish
which pages the producer has published or the consumer has popped.

## Solution

The [trace patch](tt-metal/01-residency.patch) attaches local and remote
byte addresses to ordinary NoC records and records reserve, push and pop
ranges for the Blackhole circular buffer APIs. Compute pointers use 16-byte
words. The program metadata hook samples lockstep L1 and DRAM ranges for
matching to Tracy allocation lifetimes.
Inspect address and queue coverage with `tt-profile memory ID --events`.
See [residency accounting](../../../docs/campaigns.md#data-residency).

## Limitations

Diagnostic events can perturb device timing or exhaust profiler space.
Metal 2 dataflow buffers, remote CB operations and direct pointer updates
can bypass the instrumented APIs. Missing records limit reconstruction.

## Performance

High risk for timing comparisons: additional device instructions and marker
traffic, and a host allocator query for each operation. Use for diagnostics only.

## Validation

Reference TT-XLA Diagnostics, optimisation level 2, Blackhole TT-Sim,
one cold BF16 inference step, full trace, seed 7, two workers. Combined with
[memory-occupancy](../memory-occupancy/README.md) in experimental suite
`2026-12-29_13-00-13Z_data-residency_03699b03`, snapshot
`216ebc8c914ddbe4fc19eb5793bdbd2a4af1773eeb8e7acaa96455653a1054c2`,
build `6704da9a`, TT-Metal `bb88f3fe`. Matched occupancy-only control:
`2026-12-29_12-39-50Z_memory-occupancy-l1_ef3adb88`. Both strict CPU
checks passed with no fallbacks. No gradients were requested.

| Input | Timed calls | Device span, control → traced (cycles) | Peak L1 / channel DRAM (B) | Traced RSS / reserved (MiB) |
|---|---:|---:|---:|---:|
| Tiny MLP 1×32 | 10/10 | 14,561 → 15,785 | 28,672 / 18,496 | **3324 / 3072** |
| Tiny CNN 1×32×32×32 | 9/9 | 31,463 → 33,909 | 14,528 / 20,480 | **3361 / 3072** |

Both recorded addresses for every payload command and compute push/pop
markers. The longer spans include the cost of tracing. Dispatch counts and
peak reservations were unchanged. The patch also applies to aligned TT-XLA;
execution there remains unverified. [Accounting tests](../../../projects/trace-explorer/tests/test_residency.py)
cover overwrite, partial overlap, multicast, late arrival and address reuse.

Explorer played 17 validated TT-NPE dispatches (23 MLP and 8,388 CNN
commands) and two CB-only dispatches. Both traces demonstrated carry-over
with matched allocation lifetimes. Reproduce with `TEST_NPE_CACHE` set to
either capture directory after simulation and run the
[saved playback test](../../../projects/trace-explorer/tests/test_npe_playback.py).

### Encoder-decoder CNN

`2026-12-29_13-38-14Z_encoder-decoder-residency_af2f38bc:encoder_decoder_cnn`
used the same snapshot and combined build with one worker, input `1×3×32×32`,
HiFi4 and FP32 accumulation. Strict BF16 inference passed without fallbacks.
All 24 dispatches had timing and bank samples. TT-NPE validated 9,346/9,346
addressed transfers (2,972,544 B) at 32 cycles per timestep across 23
dispatches. Dispatch 3097600 recorded only CB activity. Explorer replayed
and exported the full step, including 1,305 reserves, 1,393 pushes and
1,181 pops.

Device span was 64,406 cycles. Peak reservations were 37,516 B per L1 bank
and 40,320 B per GDDR channel. Host RSS peaked at 3,415 MiB of 4,096 MiB
reserved. No matched occupancy-only control was collected for this model.
