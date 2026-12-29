# Candidate correctness fixes

Develop opt-in fixes here and use `--experiment` for matched controls. See the
[lifecycle](../README.md#lifecycle) and [targeted checks](../../benchmarks/README.md#quick-correctness-checks).

- [Crank cast truncation](crank-cast-truncation/README.md) — preserve fractional index conversion semantics.
- [Crank scalar results](crank-scalar-results/README.md) — preserve rank-zero buffer updates.
- [Crank BF16 rounding](crank-bf16-roundtrip/README.md) — preserve explicit narrowing in training statistics.
- [Crank spatial indexing](crank-spatial-index/README.md) — gather and accumulating indexed writes.
- [Crank max-pool indices](crank-pool-indices/README.md) — preserve winners for backward; requires spatial indexing.
- [Crank training BatchNorm](crank-batch-norm/README.md) — differentiable normalisation and buffer updates.
- [Crank convolution backward](crank-conv-backward/README.md) — ordinary NCHW input, filter and bias gradients.
- [Crank erf](crank-erf/README.md) — GELU backward.
- [Memory occupancy](memory-occupancy/README.md) — optional Blackhole TT-Metal
  profiler instrumentation for dispatch-local memory reservations.
- [Data residency](data-residency/README.md) — NoC addresses and circular buffer events.

Use `--candidate SET` in an [isolated build](../README.md#isolated-builds).
Follow the [patch decision rules](../../AGENTS.md#patch-decisions).
See the [standard fixes](../fixes/README.md),
[retired experiments](../archive/README.md).
