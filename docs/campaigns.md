# Benchmark campaigns

Run a sequence of suites in a single local background process. Save a version
1 JSON file, for example `search.json` beside the `investigation` directory:

```json
{
  "version": 1,
  "name": "ResNet-18 inference",
  "stages": [
    {"id":"stock","config":"investigation/resnet18-inference.json","screen":true,"sweeps":["baseline"]},
    {"id":"full","confirm":"stock"},
    {"id":"followup","from":"full","sweeps":["executor","precision"],"screen":true},
    {"id":"verify","confirm":"followup","workers":1}
  ]
}
```

```bash
uv run tt-profile campaign validate search.json
uv run tt-profile campaign run search.json --background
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
control. `set` applies profile overrides; `patches` replaces the ordered patch
list, with `[]` selecting the stock build. Only use trusted configurations
and patches. A confirmation allows only `workers` as an override.

Stages run in order. Put independent `sweeps` in one stage to share the build
and worker pool. [Screening and confirmation](profile-capture.md#screen-and-confirm-inference-variants)
retain the normal numerical gates and instrumentation. CPU suites can exercise
the runner but cannot produce device winners. Validation previews dependent
stages before winners are known; the runner validates resolved settings again.
Duration estimates use historical medians for matching captures and the
worker limit; build time, lock contention and RAM throttling can extend them.

Pause drains active captures. Resume checks the source fingerprint, saved
settings, patch identity and builds, reuses completed stages and appends new
attempts for interrupted work. Use `resume --retry-failed` to include failed
and mismatched captures in the unfinished stage. Cancellation is terminal.
After a crash, check for orphan workers before resuming. A changed checkout
requires restoring the original sources or starting a new campaign. Repeat
`--allow-dirty` explicitly at launch and resume for uncommitted sources.

Set `min_free_gib` (default 24) and `build_free_gib` (36 for a new private
stack) in the campaign JSON. Low disk space pauses work. Review
`tt-profile archive --superseded --dry-run`; no automatic cleanup is performed.

`output/runs/campaigns/ID/` contains the frozen configuration, `campaign.json`,
`events.jsonl`, resolved and winning presets, and automatic per-stage ZIPs.
Each ZIP includes `report.json` and CSV tables for captures, samples, checks
and gradient steps. After export failure, resume retries export without
recapturing. Original suites remain in `suites/`.
