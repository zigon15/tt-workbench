# Candidate correctness fixes

Develop opt-in fixes here and use `--experiment` for matched controls. See the
[lifecycle](../README.md#lifecycle) and [targeted checks](../../benchmarks/README.md#quick-correctness-checks).

- [Aligned matmul tiles](aligned-matmul-tiles/README.md) — reject zero output tile counts.
- [Aligned sharded readback](aligned-sharded-readback/README.md) — deshard narrow gradients before conversion.
- [Aligned convolution halo](aligned-conv-halo/README.md) — split image batches that exceed the page limit.
- [Aligned sliced packing](aligned-sliced-packing/README.md) — match filter rows to row-major slices.
- [Memory occupancy](memory-occupancy/README.md) — optional Blackhole TT-Metal
  profiler instrumentation for dispatch-local memory reservations.
- [Data residency](data-residency/README.md) — NoC addresses and circular buffer events.

Use `--candidate SET` in an [isolated build](../README.md#isolated-builds).
Follow the [patch decision rules](../../AGENTS.md#patch-decisions).
See the [standard fixes](../fixes/README.md),
[retired experiments](../archive/README.md).
