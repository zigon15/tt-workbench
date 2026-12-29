# Workbench patches

Each category links to the README beside each patch set or standard fix
series. These describe the change, validation and measured performance.
See [native compiler settings and comparisons](../docs/optimisations.md)
for the standard stack.

| Category | Path under `patches/` | Selection |
|---|---|---|
| [Custom performance patches](performance/README.md) | `performance/<set>/<repo>/` | `--patch SET` |
| [Standard bug fixes](fixes/README.md) | `fixes/<repo>/NN-description/` | Standard build |
| [Candidate fixes](candidates/README.md) | `candidates/<set>/<repo>/` | `--candidate SET` |
| [Precision patches](precision/README.md) | `precision/<set>/<repo>/` | `--precision-patch SET` |
| [Retired experiments](archive/README.md) | `archive/<category>/<set>/` | Saved suite snapshots only |

[Bootstrap](../docs/setup.md#bootstrap) applies the standard fixes.
`--no-patches` keeps the selected stack's standard fixes and clears optional sets.
The [aligned TT-XLA series](fixes/aligned/README.md) includes BatchNorm
buffer isolation, saved statistics and singleton rounding, pooling ties,
scatter ordering, convolution reader sizing and reduction block counting.
The former aligned set names remain reserved for snapshots on their
original bases.
The [archived aligned experiments](archive/README.md) leave reference
TT-XLA's FP32 fixes and optional `fp32-reload` unchanged.

Name diffs `NN-description.patch`. Use unique set names across active and retired categories
(1–128 letters, digits, `.`, `_` or `-`, starting with a letter or digit).
Optional diffs use Git paths relative to `tt-metal`, `tt-mlir`, `tt-xla` or
`ttsim`. The runner applies sets in selection order and files in filename
order per repository. Keep `README.md` at the set root, outside the target
repository directories. It is excluded from patch hashes and suite snapshots.
Trace Explorer creates a starter README on import.

## Isolated builds

All trials in a patched suite share one isolated build. The first build
copies sources and objects into `output/cache/performance/` using copy-on-write
where supported. Allow space for a full stack per build.
Use trusted patches: build scripts and workers can execute their code.
Invalid diffs and dirty upstream trees block the build even with
`--allow-dirty`. For a [matched comparison](../docs/campaigns.md#comparability),
reuse the standard suite configuration in a separate patched suite.

Explicit patch flags replace the preset selection. Supply sets in dependency
order or use one `patches` array per campaign stage. `--patch`
accepts all active sets for compatibility; category-specific flags check membership.
`--precision` selects the tensor dtype independently.

## Saved selections

Version 1 stores `performance_patches` for all optional categories. Use that
key or `patches` once per suite. Older archives stored every category under
`patches/performance/`. Keep the source suite and base revisions: `patch_snapshot`
pins the original bytes and hashes for retries and reruns, including the
`p2-residual-guard` ID. Reproduce saved comparisons on their recorded base.
The current reference build rejects double application of promoted fixes.

For new runs omit `sdpa-config`, `residual-guard` (also `p2-residual-guard`)
and `bf16-roundtrip`. They are [TT-MLIR fixes 04–06](fixes/tt-mlir/README.md).
Older `training-forward` snapshots can include the cast guard. The current
`--precision-patch training-forward` selects only the optional arithmetic.

The former `layout-safety` set is standard on reference TT-XLA. Omit
`matmul-tiles` and `reduction-shards` ([TT-Metal 06–07](fixes/tt-metal/README.md)),
`sharded-readback` and `shard-grid` ([TT-MLIR 07–08](fixes/tt-mlir/README.md)).
Their names remain reserved for saved snapshots. The [combined validation](../docs/optimisations.md#combined-shard-promotion-evidence)
used TT-MLIR `3ef204e5` and TT-Metal `b651e026` before promotion.

`tracy-env-init` and `conv-padding-order` are now standard reference fixes
[TT-XLA 02](fixes/tt-xla/02-tracy-env-init/README.md) and
[TT-MLIR 09](fixes/tt-mlir/09-conv-padding-order/README.md).
Their names remain reserved. The [individual trials](../docs/optimisations.md#startup-and-convolution-candidate-checks)
used TT-XLA `450c5159` and TT-MLIR `b6dd78e0`.
