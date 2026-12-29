# Candidate correctness fixes

Develop opt-in fixes here and use `--experiment` for matched controls. See the
[lifecycle](../README.md#lifecycle) and [targeted checks](../../benchmarks/README.md#quick-correctness-checks).

- [Crank BF16 rounding](crank-bf16-roundtrip/README.md) — preserve explicit narrowing in training statistics.
- [Crank training BatchNorm](crank-batch-norm/README.md) — differentiable normalisation and buffer updates.
- [Memory occupancy](memory-occupancy/README.md) — optional Blackhole TT-Metal
  profiler instrumentation for dispatch-local memory reservations.
- [Data residency](data-residency/README.md) — NoC addresses and circular buffer events.

Use `--candidate SET` in an [isolated build](../README.md#isolated-builds).
Follow the [patch decision rules](../../AGENTS.md#patch-decisions).
See the [standard fixes](../fixes/README.md),
[retired experiments](../archive/README.md).
