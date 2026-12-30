# Dispatch memory occupancy

Opt-in TT-Metal instrumentation for Blackhole TT-Sim on TT-XLA.
Select `--candidate memory-occupancy` with a full trace.

```bash
JOBS=$(nproc --ignore=2) uv run tt-profile suite --purpose diagnostic --experiment --models tiny_mlp \
  --backend ttsim --frontend xla --size 32 --optimization-level 2 --forward-only \
  --warmup 0 --steps 1 --capture-mode full --candidate memory-occupancy
```

## Problem

Tracy's buffer lifetimes contain requested bytes per mesh. They omit bank
reservations and program-local storage. A NoC copy alone cannot establish
that a buffer changed size.

## Solution

The [profiler hook](tt-metal/01-dispatch-memory.patch) samples the active
single-chip mesh when TT-NN emits kernel metadata. It appends one record per
device and encoded runtime dispatch ID to `traces/metal/memory.jsonl`.
The sidecar avoids Tracy's message size limit and survives archiving.

Lockstep allocations reserve the same aligned address range on every
participating bank. For example, one 2 KiB page on eight lockstep DRAM
banks can reserve 2 KiB on each bank even though only one receives the
payload. The hook reads per-bank allocator statistics, adds independent
hybrid L1 ranges and unions local circular buffer and Metal 2 dataflow
buffer/scratch ranges per core. Borrowed storage is already in the allocator.
Core and DRAM endpoint coordinates use physical NoC 0.
See [measurement definitions](../../../docs/campaigns.md#dispatch-memory).

## Limitations

These are dispatch snapshots of tracked reservations. Firmware, untracked
allocators, sub-device partitions and queue fill levels are outside the
measurement. The hook needs uncached operation metadata and memory profiling.
Multi-chip meshes are excluded.
Only the reference stack was executed. The patch applies to aligned TT-XLA
but its behaviour there and hybrid per-bank allocations remain unverified.
Workbench's optional patch path excludes TT-Crank.

## Performance

Host cost is unmeasured. Risk is moderate: allocator queries, interval
merging and a file append per dispatch. No kernels or compute settings change.
Keep diagnostic timings separate from standard benchmarks.

## Validation

Reference TT-XLA Diagnostics, Blackhole TT-Sim, BF16 inference, seed 7,
one cold step, full trace, two workers. Tiny MLP input `1×32`; Tiny CNN
`1×32×32×32`. Snapshot `232ee128f472e8b768abc3e01848388fdf03180e40f87b62f13d8aebf211dd85`,
build `cf656a91`, TT-Metal `bb88f3fe`. Experiment suites:

- Level 1: `2026-12-29_12-36-17Z_memory-occupancy_911bb70e`
- Level 2: `2026-12-29_12-39-50Z_memory-occupancy-l1_ef3adb88`

| Level / model | Timed dispatches | Device span (cycles) | Peak core L1 (B) | Peak channel DRAM (B) | Host RSS / reservation (MiB) | TT-NPE timelines |
|---|---:|---:|---:|---:|---:|---:|
| 1 / MLP | 8/8 | 12,386 | 24,576 | 24,640 | **3328 / 3072** | 8/8 |
| 1 / CNN | 6/6 | 28,330 | 12,480 | 36,864 | **3343 / 3072** | 6/6 |
| 2 / MLP | 10/10 | 14,561 | 28,672 | 18,496 | **3327 / 3072** | 9/10 |
| 2 / CNN | 9/9 | 31,463 | 14,528 | 20,480 | **3353 / 3072** | 8/9 |

All strict CPU comparisons passed without fallbacks. No gradients were requested.
All 33 dispatches recorded 130 L1 banks and eight DRAM channels. Level 2 also
exercised tensor reservations in L1. Absolute diagnostic costs only; no
matched control for profiling overhead.

TT-NPE at 32 cycles/timestep initially rejected multicast route differences for
CNN dispatches 17408 and 19456 (level 1), 1824768 and 1825792 (level 2).
All four pass with the [routing correction](../../../docs/campaigns.md#tt-npe-timelines).
Level-2 dispatches 152576 (MLP) and 1826816 (CNN) had no payload commands.
Reproduce with `tt-profile npe simulate SUITE_ID:MODEL --step 0`.
The memory snapshots are independent of route validation.
See the [encoder-decoder CNN capture](../data-residency/README.md#encoder-decoder-cnn)
for combined validation with data residency tracing.

Regression coverage: [accounting](../../../packages/tt-memory/tests/test_occupancy.py),
[CLI](../../../projects/profiler/tests/test_memory_cli.py) and
[map and exports](../../../projects/trace-explorer/tests/test_memory_overlay.py).
Set `TEST_OCCUPANCY` to a capture directory with cached NPE data to run the
offline playback check, including gaps.
