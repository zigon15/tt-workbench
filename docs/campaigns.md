# Benchmark campaigns

A campaign runs an ordered sequence of suites and exports each stage.
Choose a [campaign or preset](../benchmarks/README.md) and complete
[TT-Sim setup](reference.md#blackhole-simulator-and-tt-xla) for device captures.

## Run and monitor

Validate before launching. Commit new settings first so the source
fingerprint stays stable. Review [retention](profile-capture.md#archive-saved-runs)
and free space before a large search.

```bash
uv run tt-profile campaign validate benchmarks/campaigns/resnet18-campaign.json
uv run tt-profile campaign run benchmarks/campaigns/resnet18-campaign.json --background
uv run tt-profile campaign status ID
uv run tt-profile campaign watch ID
uv run tt-profile campaign export ID --destination results.zip
```

Replace `ID` with the launch result or use `campaign list`. In Trace Explorer,
**Runs → Campaigns** shows worker activity and controls. Closing the viewer
leaves background campaigns running.

- `campaign pause ID` drains active captures. `campaign resume ID --background`
  verifies sources, settings, patch identities and builds, reusing completed
  stages. Add `--retry-failed` to include failures and mismatches in the
  interrupted stage. Export failures can resume without recapturing.
- After a crash, check for orphan workers. A changed checkout requires
  restoring the original sources or starting a new campaign. Repeat
  `--allow-dirty` explicitly for an approved dirty checkout.
- **`campaign cancel ID` is terminal.** Use pause to continue later.
- Campaigns pause below `min_free_gib` (24 GiB by default) and check
  `build_free_gib` (36 GiB) before first use of each patched build, even
  when cached. These thresholds do not predict actual disk use.

Use `--json` for structured status and `--output STORE` to select a run store.
`output/runs/campaigns/ID/` holds frozen settings, state, events, presets and
stage ZIPs. The original captures remain under `suites/`. Inspect `report.json`
and the CSV tables for checks, samples, gradients and compilation. `shortlists.csv`
compares ranks eligible in both screen and full captures. Adaptive campaigns
include [resources.csv](profile-analysis.md#runs-dashboard-and-history-chart).

`tt-profile compilation ID --json` accepts a campaign, suite or run ID.
Review peak RSS against reservations and check cache hits. XLA and JIT times
can overlap. Estimates use historical capture times and available workers;
builds, locks, cache state and RAM pressure can change the ETA.

## Define stages

Save version 1 JSON under `benchmarks/campaigns/`. Paths are relative to the
campaign file. Validation previews dependent stages using projected counts;
actual selections depend on eligible measurements.

```json
{
  "version": 1,
  "name": "ResNet-18 inference",
  "stages": [
    {"id":"stock","config":"../presets/resnet18-inference.json","patches":[],"screen":true,"sweeps":["baseline"]},
    {"id":"full","confirm":"stock"},
    {"id":"followup","from":"full","variant":"infer-64--native","screen":true,"sweeps":["executor","precision"]},
    {"id":"verify","confirm":"followup","workers":1}
  ]
}
```

Each stage needs a unique `id` and one input:

| Input | Selection |
|---|---|
| `config` | Suite object or path to a preset |
| `from` | Fastest eligible median device span per comparable group in an earlier stage. Use `variant` for an exact trial or `selection` for a pinned `preferred` or `baseline` result. Missing selections pause execution. |
| `confirm` | [Shortlist](profile-capture.md#screen-and-confirm-inference-variants) from an earlier screen. Only scheduling overrides are allowed. |

`where` filters original fields before ranking, e.g. `{"size":224,"optimization_level":2}`.
`set` overrides selected profiles. `patches` replaces the ordered
[optional sets](../patches/README.md); `[]` selects the standard build.
Use only trusted configurations. Independent [sweeps](profile-capture.md#search-compiler-settings)
share a build and worker pool. Alternatively supply a `matrix` and put
`screen` on the stage. Invalid or duplicate matrix trials fail validation.

Set `"adaptive_workers":true,"workers":6,"ram_target":80` at the root or on
a stage for [adaptive scheduling](profile-capture.md#adaptive-workers).
Stage overrides take priority. Confirmation inherits adaptive settings by
default. Keep the scheduling mode, target and cap matched across comparisons.

## Leaderboard

```bash
uv run tt-profile leaderboard --model resnet18 --size 64 --target 90
uv run tt-profile leaderboard --campaign ID --include-excluded --export results.zip
uv run tt-profile leaderboard --preset RUN_ID > winner.json
```

**Runs → Leaderboard** ranks current attempts by median full-step device span.
Groups match workload, fixture, precision, execution path, layout, base stack,
workers and instrumentation. Standard and patched builds rank separately.
Eligibility requires stable sources and build identities, default numerical
limits, passing checks and training quality where applicable, complete timings
and zero fallbacks. Diagnostic captures are excluded. Use matched full traces
to report gains.

Pin a result with `--baseline RUN_ID` or `--preferred RUN_ID`; repeat to clear.
Savings use the pinned baseline or first eligible standard `control` in ID order
and the fastest eligible standard result. Missing references leave gains and
remaining cycles blank. The default reduction target is 90%. Export includes
`report.json` and `results.csv`.

## Design a compiler sweep

Use **New run → Compiler → Design sweep** for TT-Sim inference. Preview
exclusions, time and storage before saving a suite or adding a campaign stage.
For the CLI, save this example as `matrix.json` at the workspace root:

```json
{"config":"benchmarks/presets/resnet18-inference.json",
 "sweep":{"mode":"all","axes":{"aot_autograd":[false,true],"fx_fusion":[null,false]}}}
```

`uv run tt-profile sweep matrix.json --save suite.json` previews and saves
eligible profiles. Modes: `one` (one setting at a time plus control), `all`
(combinations), `explicit` (a `variants` list) or `template` (a `templates`
list of sweep names). `null` restores the compiler default. The limit is
4,096 trials. Templates retain labelled controls. Use `screen:false` in a
standalone preview to preserve timed instrumentation.
