# Workbench patches

Each patch guide explains the problem, solution, validation and performance. For untimed paths the risk describes a plausible cost based on the code. See [native compiler settings and comparisons](../docs/optimisations.md) for the standard stack.

| Performance risk | Basis for the estimate |
|---|---|
| Negligible | No expected change to device execution |
| Low | Limited additional work on a narrow path |
| Moderate | Extra traffic, dispatches or local memory pressure |
| High | Substantial extra computation, storage or loss of parallelism |
| Unknown | Insufficient evidence to assess cost |

| Category | Path under `patches/` | Selection |
|---|---|---|
| [Custom performance patches](performance/README.md) | `performance/<set>/<repo>/` | `--patch SET` |
| [Standard bug fixes](fixes/README.md) | `fixes/<set>/<repo>/` | Standard build |
| [Candidate fixes](candidates/README.md) | `candidates/<set>/<repo>/` | `--candidate SET` |
| [Precision patches](precision/README.md) | `precision/<set>/<repo>/` | `--precision-patch SET` |
| [Retired experiments](archive/README.md) | `archive/<category>/<set>/` | Saved suite snapshots only |

[Bootstrap](../docs/setup.md#bootstrap) applies [one ordered series](fixes/series.json) from [the shared revision lock](../revisions.lock). `--no-patches` keeps the standard fixes and clears optional sets. TT-Crank uses the backend portion of the series. Historical reference measurements remain available for offline inspection.

### Frontend compatibility

Run `uv run tt-profile patches` for eligibility, or `uv run tt-profile patches --json` for the catalogue. `patch_compatibility` maps each set to its excluded frontends and reasons. An empty mapping means both are eligible. Workbench checks actual target repositories and uses Git to inspect the old and new paths of TT-MLIR changes. A change under `tt-crank/` requires Crank, a `tt-xla` change requires XLA, and TT-Metal and shared TT-MLIR paths can target either. A selection must work in its entirety, including dependencies. Both frontends require the locked simulator binary. The private build checks patch application against the actual sources before copying them. Eligibility alone establishes neither build success nor device correctness.

Names such as `crank-native-scatter` are stable identifiers. Use the same set on both frontends. For a local preview of independent controls and candidates without running any models:

```bash
uv run tt-profile benchmark validate full --local --frontend both --crank-execution compiled --patch aligned-native-halo --crank-patch aligned-native-halo
```

Name diffs `NN-description.patch`. Use unique set names across active and retired categories (1–128 letters, digits, `.`, `_` or `-`, starting with a letter or digit). Optional diffs use Git paths relative to `tt-metal`, `tt-mlir`, `tt-xla` or `ttsim`. The runner applies sets in selection order and files in filename order per repository. Keep `README.md` at the set root, outside the target repository directories. It is excluded from patch hashes and suite snapshots. Keep standalone candidate regressions in `<set>/<repo>/tests/`. Like standard regressions these move with the set. They are versioned in the Workbench source snapshot, outside the compiler patch manifest. Trace Explorer creates a starter README on import.

## Lifecycle

Keep independently reversible changes in separate sets. Follow the [grouped testing rules](../AGENTS.md#patch-combination-approval) and keep each regression with its patch. After [review](../AGENTS.md#patch-decisions), promote, retain or archive the sets as approved. For promotion move the whole set, then register its files in the [ordered series](fixes/series.json). A failed test during development can still warrant investigation. Concluded unsuccessful experiments retain their original bytes and a retirement decision. Benchmark accepted changes from a committed snapshot.

## Isolated builds

All trials in a patched suite share one isolated build. Candidate sets may use `fixes.json` to pin unchanged standard patches by manifest ID and SHA-256. The first build copies sources and objects into `cache/performance/` under the [stack root](../docs/setup.md#checkout-and-output) using copy-on-write where supported. Allow space for a full stack per build. Use trusted patches: build scripts and workers can execute their code. Invalid diffs and dirty upstream trees block the build even with `--allow-dirty`. For a [matched comparison](../docs/campaigns.md#comparability), reuse the standard suite configuration in a separate patched suite.

Explicit patch flags replace the preset selection. Supply sets in dependency order or use one `patches` array per campaign stage. `--patch` accepts all active sets for compatibility; category-specific flags check membership. `--precision` selects the tensor dtype independently.

### Standalone regressions

`JOBS=$(nproc --ignore=2) uv run tt-profile regressions --experiment SUITE_ID` checks [native candidates](candidates/README.md#native-replacements) in a finished suite. Keep the private build, original source snapshot, patch archive and pinned Podman image. The command takes the stack lock, verifies the suite and build, then mounts the private stack read-only. A separate runner snapshot allows checking an older suite without rebuilding. Use trusted builds only.

Crank's `tt_crank_python` build supports `--only host` for segmented halo geometry. It lacks the standalone compiler and operator test tools; requests for those checks fail explicitly. TT-XLA operator checks cover native scatter and the four matmul readers when selected.

Select `--only compiler` for TT-MLIR FileCheck, `--only host` for halo geometry or `--only operator` for direct BF16 TT-NN matmul tests. FileCheck uses TT-MLIR's built-in Blackhole mock because XLA's bundled P150 descriptor predates the aligned schema. The mock reserves one dispatch column, matching the built-in 10×11 grid. Only operator tests load the Blackhole TT-Sim environment and enable slow dispatch. The [model captures](../docs/setup.md#compatibility) use a separate 10×13 simulator grid.

Each test file runs in its own container with a 5 GiB memory limit and a temporary cache. The suite's `regressions/` directory retains each attempt's report, logs and pytest XML, separately from numerical rankings and performance history. Missing or skipped operator results cannot pass.

## Saved selections

Version 1 stores `performance_patches` for all optional categories. Use that key or `patches` once per suite. Older archives stored every category under `patches/performance/`. Keep the source suite and base revisions: `patch_snapshot` pins the original bytes and hashes for retries and reruns, including the `p2-residual-guard` ID. Reproduce saved comparisons on their recorded base. Both standard selections reject double application of promoted fixes.

Saved names remain reserved. Omit the following sets from new runs:

| Snapshot IDs | Standard implementation |
|---|---|
| `sdpa-config`, `residual-guard` / `p2-residual-guard`, `bf16-roundtrip` | [Attention](fixes/sdpa-config/README.md), [residuals](archive/fixes/residual-guard/README.md), [rounding](fixes/bf16-roundtrip/README.md) |
| `layout-safety`, `matmul-tiles`, `reduction-shards`, `sharded-readback`, `shard-grid` | [Layout safety](fixes/layout-safety.md) and [reduction routing](fixes/reduction-shards/README.md) |
| `tracy-env-init`, `conv-padding-order` | [Reference TT-XLA 02](archive/fixes/tracy-env-init/README.md) and [TT-MLIR 09](fixes/conv-padding-order/README.md) |
| `conv-halo-capacity`, `conv-sliced-weight-packing` | [Reference TT-MLIR 10](fixes/conv-halo-capacity/README.md) and [TT-Metal 08](fixes/conv-sliced-weight-packing/README.md) |
| Aligned CNN selections | [Standard series](fixes/series.json) and [historical snapshot](archive/candidates/aligned-cnn/README.md) |
| `sdpa-precision-config`, `conv-padding-queries`, `reduce-height-ownership` | Aligned [TT-MLIR 04](fixes/sdpa-config/README.md), [TT-MLIR 09](fixes/conv-padding-order/README.md) and [TT-Metal 07](fixes/reduction-shards/README.md) |
| `matmul-transpose-shards`, `conv-transpose-weight-dtype`, `conv-transpose-shard-consistency` | [Aligned transpose fixes](fixes/README.md#aligned-transpose-fixes) |
| `matmul-reuse-transpose-a`, `matmul-reuse-transpose-b`, `matmul-mcast-transpose-b` | [Aligned matmul readers](fixes/README.md#aligned-transpose-fixes) |
| `aligned-matmul-tiles`, `aligned-sharded-readback` | [Empty tile validation](fixes/matmul-tiles/README.md) and [gradient readback](fixes/sharded-readback/README.md) |
| `aligned-conv-halo`, `aligned-sliced-packing` | [Halo capacity](fixes/conv-halo-capacity/README.md) and [sliced weight packing](fixes/conv-sliced-weight-packing/README.md) |
| `crank-cast-truncation`, `crank-scalar-results`, `crank-spatial-index`, `crank-pool-indices`, `crank-conv-backward`, `crank-erf` | [Aligned series](fixes/README.md) in capture order, including the scatter builder before indexed pooling. [Verification](../docs/crank.md#candidate-decisions). |
| `crank-bf16-roundtrip`, `crank-batch-norm` | [Shared rounding guard](fixes/bf16-roundtrip/README.md) followed by [Crank training BatchNorm](fixes/crank-batch-norm/README.md). Preserve both saved orders for replay. |
| `crank-scatter-row`, `crank-mock-mesh`, `crank-transpose-compute` | [Scatter rows](fixes/crank-scatter-row/README.md), [mock mesh logging](fixes/crank-mock-mesh/README.md) and [transposed convolution queries](fixes/crank-transpose-compute/README.md), in the order tested in `37b39c8b`. |

Older `training-forward` snapshots can include the cast guard. The current `--precision-patch training-forward` selects only the optional arithmetic.

The [combined shard validation](../docs/operator-results.md#combined-shard-promotion-evidence) used TT-MLIR `3ef204e5` and TT-Metal `b651e026` before promotion.

The [startup and padding trials](../docs/operator-results.md#startup-and-convolution-candidate-checks) used TT-XLA `450c5159` and TT-MLIR `b6dd78e0`.
