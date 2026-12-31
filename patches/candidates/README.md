# Candidate patches

Develop opt-in candidates here and use `--experiment` for matched controls. See the [lifecycle](../README.md#lifecycle) and [targeted checks](../../benchmarks/README.md#quick-correctness-checks).

## Crank performance candidates

Untested, independent `--candidate` sets for the standard aligned TT-Crank build:

- [Spatial embedding](crank-spatial-embedding/README.md) — share nearest-neighbour indices across channels.
- [Parameter tiling](crank-parameter-tiling/README.md) — prepare static linear parameters on the host.
- [Pool flatten](crank-pool-flatten/README.md) — combine spatial axes before transposing pooled features.

## Instrumentation

- [Memory occupancy](memory-occupancy/README.md) — optional Blackhole TT-Metal profiler instrumentation for dispatch-local memory reservations.
- [Data residency](data-residency/README.md) — NoC addresses and circular buffer events.

Use `--candidate SET` in an [isolated build](../README.md#isolated-builds). Follow the [patch decision rules](../../AGENTS.md#patch-decisions). See the [standard fixes](../fixes/README.md), [retired experiments](../archive/README.md).
