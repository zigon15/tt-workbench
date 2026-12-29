# Candidate correctness fixes

Develop opt-in fixes here and use `--experiment` for matched controls. See the
[lifecycle](../README.md#lifecycle) and [targeted checks](../../benchmarks/README.md#quick-correctness-checks).

- [Aligned matmul tiles](aligned-matmul-tiles/README.md) — reject zero output tile counts.
- [Aligned sharded readback](aligned-sharded-readback/README.md) — deshard narrow gradients before conversion.

Use `--candidate SET` in an [isolated build](../README.md#isolated-builds).
Follow the [patch decision rules](../../AGENTS.md#patch-decisions).
See the [standard fixes](../fixes/README.md),
[retired experiments](../archive/README.md).
