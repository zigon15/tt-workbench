# Candidate correctness fixes

Develop opt-in fixes here and use `--experiment` for matched controls. See the
[lifecycle](../README.md#lifecycle) and [targeted checks](../../benchmarks/README.md#quick-correctness-checks).

- [Scatter rows](crank-scatter-row/README.md) — reject outputs split across physical pages.
- [Crank mock meshes](crank-mock-mesh/README.md) — retain mesh lifecycle logs for profiling.
- [Transposed convolution queries](crank-transpose-compute/README.md) — propagate the compute configuration to OpModel.
- [Memory occupancy](memory-occupancy/README.md) — optional Blackhole TT-Metal
  profiler instrumentation for dispatch-local memory reservations.
- [Data residency](data-residency/README.md) — NoC addresses and circular buffer events.

See the [combined Crank verification](../../docs/crank.md#level-2-scatter-and-compiler-queries)
for the three level 2 candidates.

Use `--candidate SET` in an [isolated build](../README.md#isolated-builds).
Follow the [patch decision rules](../../AGENTS.md#patch-decisions).
See the [standard fixes](../fixes/README.md),
[retired experiments](../archive/README.md).
