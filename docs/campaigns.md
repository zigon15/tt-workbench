# Benchmark campaigns

Run a sequence of suites in a single local background process. Choose an
[existing campaign](../benchmarks/README.md) or save a version 1 JSON file
in `benchmarks/campaigns/`, for example `search.json`:

```json
{
  "version": 1,
  "name": "ResNet-18 inference",
  "stages": [
    {"id":"stock","config":"../presets/resnet18-inference.json","screen":true,"sweeps":["baseline"]},
    {"id":"full","confirm":"stock"},
    {"id":"followup","from":"full","sweeps":["executor","precision"],"screen":true},
    {"id":"verify","confirm":"followup","workers":1}
  ]
}
```

Validate the file, then commit new configurations before starting captures.

```bash
uv run tt-profile campaign validate benchmarks/campaigns/search.json
uv run tt-profile campaign run benchmarks/campaigns/search.json --background
uv run tt-profile campaign list
uv run tt-profile campaign status ID
uv run tt-profile campaign watch ID
uv run tt-profile campaign pause ID
uv run tt-profile campaign resume ID --background
uv run tt-profile campaign cancel ID
uv run tt-profile campaign export ID --destination results.zip
```

Use `--json` for structured output. `--output STORE` selects a run store.
Each stage has a unique ID and one input: `config` (suite object or path
relative to the campaign file), `confirm` (earlier screen ID), or `from`
(earlier stage ID, lowest eligible median device span per matched workload).
Use `variant` with `from` to require a specific passing variant, including a
control. `where` filters the original profile fields before ranking, for
example `{"size":224,"optimization_level":2}`. A missing qualifying
reference pauses execution. `set` applies profile overrides; `patches` replaces the ordered patch
list of [candidate fixes](../patches/candidates/README.md),
[performance experiments](../patches/performance/README.md) and
[precision patches](../patches/precision/README.md). Use `[]` for
the [standard build](../patches/fixes/README.md) or e.g.
`"patches": ["bf16-roundtrip", "training-forward"]` to combine a candidate
with an optional precision patch.
Only use trusted configurations and patches. Confirmations accept scheduling
overrides only.

Set `"adaptive_workers": true, "workers": 10, "ram_target": 80` at the
campaign root or on an individual stage to enable [adaptive scheduling](profile-capture.md#adaptive-workers).
Stage overrides take priority. A stage can set `"adaptive_workers": false`
to opt out. An adaptive screen passes its settings to confirmation by default.
Keep worker settings matched when comparing results. Frozen campaigns retain
the settings they were launched with.

Stages run in order. Put independent `sweeps` in one stage to share the build
and worker pool. [Screening and confirmation](profile-capture.md#screen-and-confirm-inference-variants)
retain the normal numerical gates and instrumentation. CPU suites can exercise
the runner but cannot produce device winners. Validation previews dependent
stages before winners are known; the runner validates resolved settings again.
Instead of `sweeps`, a stage can supply a `matrix` object using the sweep
format below. Keep `screen` at stage level. Campaign matrices reject invalid
or duplicate trials. See the [ResNet-18 campaign](../benchmarks/campaigns/resnet18-campaign.json).
Duration estimates schedule historical median capture times using the worker
limit, launch priority, RAM reservations and exclusive training rules. The
runner refreshes each estimate after setup using the resolved profiles,
remaining attempts and available RAM. Build time, lock contention and cache
state can affect elapsed time. Missing duration history leaves the ETA unknown.
The campaign worker table shows peak host RSS beside reserved RAM in GiB.
Adaptive stages refresh the ETA using the observed peak concurrency, active
elapsed times and historical durations of unfinished work. The ETA remains
unknown while waiting for memory with no active worker or when a capture
exceeds its historical duration. `campaign status`, `watch` and Trace
Explorer show the last memory sample and reason for holding or launching.

Pause drains active captures. Resume checks the source fingerprint, saved
settings, patch identity and builds, reuses completed stages and appends new
attempts for interrupted work. Use `resume --retry-failed` to include failed
and mismatched captures in the unfinished stage. Cancellation is terminal.
After a crash, check for orphan workers before resuming. A changed checkout
requires restoring the original sources or starting a new campaign. Repeat
`--allow-dirty` explicitly at launch and resume for uncommitted sources.

The campaign pauses below `min_free_gib` (default 24 GiB). Before the first
use of each patched build in the campaign, it also checks `build_free_gib`
(default 36 GiB), even if the build is cached. These are free-space thresholds;
actual storage use depends on the build and filesystem. Review
`tt-profile archive --superseded --dry-run`; no automatic cleanup is performed.

`output/runs/campaigns/ID/` contains the frozen configuration, `campaign.json`,
`events.jsonl`, resolved and winning presets, and automatic per-stage ZIPs.
Each ZIP includes `report.json` and CSV tables for captures, samples, checks
and gradient steps. After export failure, resume retries export without
recapturing. Original suites remain in `suites/`.
For adaptive captures the [resource history](profile-analysis.md#metric-meanings)
is included in `report.json` and `resources.csv`, including earlier attempts.
Use `tt-profile compilation ID [--json]` with a campaign, suite or run ID
to inspect warm-up and measured host times, XLA compilation, TT-Metal JIT
source hits and CPU reference reuse. Completed workers show the summary in
Trace Explorer. Exports include `compilation.csv`. XLA and JIT accumulators
can overlap; stack preparation is shared by a suite. Build-once deduplication
is local to a process. Missing counters remain unavailable. Older captures
use the rounded XLA log when present. `--jit-diagnostics` requests verbose
native logs for separate diagnostic captures excluded from rankings.
`shortlists.csv` compares ranks across screen and full traces using only
variants eligible in both captures. Ties share rank. Hover over a confirmation
stage in Trace Explorer to see the same ranks.

## Leaderboard

Open **Runs → Leaderboard** or use:

```bash
uv run tt-profile leaderboard --model resnet18 --size 64 --target 90
uv run tt-profile leaderboard --campaign ID --include-excluded --export results.zip
uv run tt-profile leaderboard --preferred RUN_ID
uv run tt-profile leaderboard --baseline RUN_ID
uv run tt-profile leaderboard --preset RUN_ID > winner.json
```

Only the current attempt of each capture is ranked. Group IDs match the
workload, fixture, precision, execution path, layout, base stack, worker
count and instrumentation. Each group ranks standard and patched builds
separately by median full-step span. Excluded rows explain failures.
Screen results are provisional. Use matched full traces to report gains.

Saved percentages use the first eligible `control` on the standard build
in ID order or your pinned baseline, and the fastest eligible trial on the
standard build. Missing references leave gains and remaining cycles blank.
The default target is a 90% reduction.
The ZIP contains `report.json` and `results.csv`. Pinning the same capture
again clears the selection. A `from` stage can specify `"selection":"preferred"`
or `"selection":"baseline"` to require those pins in its source suite.

## Design a compiler sweep

Choose **New run → Compiler → Design sweep** with TT-Sim inference selected.
Choose one setting at a time (includes a control), all combinations, an
existing template, or explicit JSON overrides. Preview exclusions, inspect
the estimated duration and storage, then use the variants in the normal
editor, save a suite or append it to a campaign configuration. Unknown
estimates mean matching history is incomplete.

For a headless preview save this as `matrix.json` in the repository root:

```json
{"config":"benchmarks/presets/resnet18-inference.json",
 "sweep":{"mode":"all","axes":{"aot_autograd":[false,true],"fx_fusion":[null,false]}}}
```

`uv run tt-profile sweep matrix.json --save suite.json` prints JSON and
writes an ordinary suite of eligible profiles. Modes are `one`, `all`,
`explicit` (use `variants` with a list of overrides) and `template` (use
`templates` with a list of compiler sweep names). `null` restores the
compiler default. The preview excludes duplicates among generated settings
and bounds the search to 4096 trials. Templates retain labelled controls.
Set `screen` to `false` to preserve existing timed instrumentation.
