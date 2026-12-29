# Candidate correctness fixes

Develop opt-in fixes here and use `--experiment` for matched controls. See the
[lifecycle](../README.md#lifecycle) and [targeted checks](../../benchmarks/README.md#quick-correctness-checks).

These independent ports target [aligned TT-XLA](../../docs/stack-alignment.md#fix-audit).
Each requires only the standard backend. Neither standard selection changes.

| Component | Candidate | Scope |
|---|---|---|
| TT-MLIR | [sdpa-precision-config](sdpa-precision-config/README.md) | Preserve the requested attention arithmetic |
| TT-MLIR | [conv-padding-queries](conv-padding-queries/README.md) | Keep compiler and runtime convolution geometry consistent |
| TT-Metal | [reduce-height-ownership](reduce-height-ownership/README.md) | Route height reductions between different width shards |

Use `--candidate SET` in an [isolated build](../README.md#isolated-builds).
Follow the [patch decision rules](../../AGENTS.md#patch-decisions).
See the [standard fixes](../fixes/README.md),
[retired experiments](../archive/README.md).
