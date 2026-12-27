# Workbench patches

[Bootstrap](../docs/setup.md#bootstrap) applies the standard fixes.
`--no-patches` keeps those fixes and clears optional sets.

| Category | Path under `patches/` | Selection |
|---|---|---|
| [Validated correctness fixes](fixes/README.md) | `fixes/<repo>/` | Standard build |
| [Candidate fixes](candidates/README.md) | `candidates/<set>/<repo>/` | `--candidate SET` |
| [Performance experiments](performance/README.md) | `performance/<set>/<repo>/` | `--patch SET` |
| [Optional arithmetic changes](precision/README.md) | `precision/<set>/<repo>/` | `--precision-patch SET` |

Name diffs `NN-description.patch`. Use unique set names across categories
(1–128 letters, digits, `.`, `_` or `-`, starting with a letter or digit).
Optional diffs use Git paths relative to `tt-metal`, `tt-mlir`, `tt-xla` or
`ttsim`. The runner applies sets in selection order and files in filename
order per repository.

## Isolated builds

All trials in a patched suite share one isolated build. Use trusted patches: build scripts
and workers can execute their code. Invalid diffs and dirty upstream trees
block the build even with `--allow-dirty`. For a [matched comparison](../docs/campaigns.md#comparability),
reuse the standard suite configuration in a separate patched suite.

Explicit patch flags replace the preset selection. Supply sets in dependency
order or use one `patches` array per campaign stage. `--patch`
accepts all sets for compatibility; category-specific flags check membership.
`--precision` selects the tensor dtype independently.

## Saved selections

Version 1 stores `performance_patches` for all optional categories. Use that
key or `patches` once per suite. Older archives stored every category under
`patches/performance/`. Keep the source suite and base revisions: `patch_snapshot`
pins the original bytes and hashes for retries and reruns, including the
`p2-residual-guard` ID. The original `training-forward` candidate
split into `--candidate bf16-roundtrip --precision-patch training-forward`;
selecting both locally produces a new manifest and build identity.
