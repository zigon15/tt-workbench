# Capture and export a model profile

Follow the [quick start](../README.md#quick-start) first. For device traces,
complete [TT-Sim setup](reference.md#blackhole-simulator-and-tt-xla).
Already have a capture? [Export it](#export-a-saved-run) or
[interpret its measurements](profile-analysis.md).

## Choose a workload

Choose a [model and size](../models/README.md#workloads). Native training
reuses the same weights, input and output gradient, clearing gradients
each step without an optimiser update. Use `--forward-only` for inference.

```bash
uv run tt-profile run tiny_cnn --backend cpu --steps 2
```

Use the printed directory name as `RUN_ID`. The default store is
`output/runs/`; `--output DIR` selects another for the CLI and viewer.
`--warmup` adds steps before the `--steps` measured steps. All steps
undergo [numerical checks](reference.md#backward-path-and-numerical-gates).

| TT-Sim `--capture-mode` | Records | Preset settings |
|---|---|---|
| `minimal` (CLI default) | Operations without device timing | `device_timing: false`, `noc: false` |
| `benchmark` | Device timing and memory for screening | `device_timing: true`, `noc: false` |
| `full` (desktop default, `--noc`) | Timing plus detailed network traffic and core activity | `device_timing: true`, `noc: true` |

Instrumentation changes kernel code. Compare captures in the same mode.

### Trace ReLU gradients

Use **Checks & runtime → ReLU probes** or `--probe-relu 'layer4.*'` for
out-of-place `nn.ReLU` modules. This requires native training and, on
TT-Sim, the metadata executor.

```bash
uv run tt-profile run tiny_cnn --backend cpu --steps 1 --probe-relu '*'
uv run tt-profile analyse RUN_ID --probes
```

CPU hooks and extra compiled outputs capture [masks and local gradients](profile-analysis.md#relu-probes).
Missing or ambiguous probes fail the diagnostic. Extra outputs can change
fusion, placement and memory. Repeat without probes for performance comparisons.

## Capture from Trace Explorer

Open `uv run tt-explorer-ui` with the profiler installed and press Ctrl+N.
The standalone viewer supports offline browsing, comparison and export.

1. Choose the backend. **New run** starts with all eight benchmarks, TT-Sim
   full capture and native training. Clear **Select multiple models** for a
   single run. Select CPU for a local capture without TT-Sim.
2. Set size, passes, steps and math fidelity per row. **Options…** edits one
   row. Shared fields marked **Mixed** override all selected rows when edited.
   **Compiler default** omits an override; **Off** disables it explicitly.
3. Choose **Checks & runtime** for tolerances, profiler buffers and timeouts.
   **Save preset** writes [reusable JSON](#reuse-a-preset-in-the-cli).
4. Choose **Run profile**. Open **Checks** for mismatches or **Open partial
   trace** after a failure or cancellation. Full logs remain under `logs/`.

Right-click a result for **View configuration**, **Run again** (saved settings)
or **Duplicate and edit** (change settings). Both use the current code.

## Capture a reproducible pair

Start from clean Workbench and TT checkouts, including submodules.
`--allow-dirty` or **Allow dirty working trees** applies to one invocation.
Review recorded diffs for private edits before sharing. Untracked contents
are fingerprinted; keep copies separately.

```bash
uv run tt-profile run resnet18 --backend cpu --precision bfloat16 --size 64 --steps 1 --forward-only
uv run tt-profile run resnet18 --backend ttsim --reference CPU_RUN_ID --steps 1 --noc
uv run tt-profile compare CPU_RUN_ID TT_RUN_ID
```

Replace the IDs with printed directory names or paths. `--reference` reuses
the fixture, seed, size and mode and defaults to the reference step count.
Omit `--seed` and `--size`. Match the step count for `compare`. Each capture
checks against eager CPU at its selected precision, even when the saved
fixture has a different dtype. Check `reference_precision` and `fixture_sha256`.

## Reuse a preset in the CLI

```bash
uv run tt-profile run --config /path/to/run/manifest.json --steps 3
uv run tt-profile suite --config output/runs/suites/SUITE_ID/configuration.json
```

`--config` accepts a saved manifest or version 1 preset. For example:
`{"version":1,"experiment":"tiny_mlp","backend":"cpu","backward":"none"}`.
Use underscores for [compiler flags](reference.md#compiler-settings).
CLI overrides apply to every selected profile. Remove `tt_python` from old
presets and update reference paths after moving a store.

## Profile a suite

```bash
uv run tt-profile suite --models tiny_cnn tiny_mlp --backend ttsim \
  --forward-only --noc --warmup 1 --steps 3 --workers 2
```

Each simulator uses a separate process, Tracy connection and temporary files.
Static scheduling defaults to six slots; `--workers auto` uses half the
logical CPUs up to six. It checks RAM at startup, leaves 1 GiB spare and
allows at least one capture. TT-Sim ResNet-18 and AlexNet training run alone.
Slow constant preparation and larger inputs get priority. Use `--workers 1`
for preset order, final verification and comparable host timings.

| TT-Sim workload | RAM reservation per worker |
|---|---|
| Tiny, residual and encoder-decoder CNN | 5 GiB native training; 4 GiB full inference for residual and encoder-decoder; otherwise 3 GiB |
| ResNet-18 inference | 6 GiB normally; 5 GiB at 32/64 pixels with BF16 folding and CPU constants; 9 GiB for 224 full without folding |
| ResNet-18 inference with device constants | 22 GiB for 224 full; otherwise 9 GiB |

Reservations guide scheduling. Compare `peak_host_rss_bytes` with
`reservation_gib` and `memory_budget_gib` in `tt-profile compilation SUITE_ID --json`.
Exclusive training reserves the budget. Older runs can lack reservations;
interrupted runs can miss peaks. See [model policies](../models/src/tt_experiments/__init__.py).

Workers have no default deadline. `--timeout SECONDS` covers startup through
execution; `--no-timeout` clears a saved limit. Five minutes without activity
triggers a warning. Inspect stage, logs and RSS before cancelling. Fatal
signals and native aborts end the capture even if Tracy stalls. Export and
shutdown have separate limits.

Ctrl+C cancels the job. To cancel selected keys or retry unfinished work:

```bash
uv run tt-profile cancel SUITE_ID --models tiny_cnn
uv run tt-profile suite --retry SUITE_ID
```

`--fail-fast` skips queued work after a failure. **Retry unfinished** creates
a new suite for failed, mismatched or interrupted captures.

### Adaptive workers

Enable **Adaptive workers** or add `--adaptive-workers --workers 10 --ram-target 80`.
The default adaptive cap is ten; `auto` uses half the logical CPUs up to ten.
Explicit caps apply, including one. `--no-adaptive-workers` clears the mode.

- Start up to six workers within reservations. Sample available host and cgroup
  RAM, CPU, swap and memory pressure every second. The target (1–90%) is soft.
  Each launch must leave at least 4 GiB and 10% free in both host and cgroup.
- After memory stays within 512 MiB for 15 seconds, admit one additional
  worker at a time, at least 20 seconds apart. Initial slots can refill sooner.
  Swap or pressure suspends admission; missing telemetry limits it to one worker.
  An impossible reservation raises a safety margin error.
- Budget new workers at the larger of their reservation and matching historical
  peak plus 10% (at least 512 MiB extra). With two passing matches and recent
  anonymous RSS, estimate remaining growth from the padded peak less resident
  memory. Stale or missing samples retain the full estimate. Stored reservations
  and exclusive training rules stay in effect.

Inspect `history_samples`, `historical_peak_bytes` (including failed attempts)
and [resource history](profile-analysis.md#runs-dashboard-and-history-chart).
Match worker cap, scheduling mode and RAM target across comparisons.

### CPU fixtures and kernel cache

`output/cache/fixtures/` shares verified inputs and eager references across
matching model sources, environment, shapes, seeds, precision and backward
mode. Each run keeps private copies and checks its own outputs.
`--refresh-fixture` regenerates both files.

Stable paths in `output/cache/runtime/` and `output/cache/kernels/` allow
TT-Metal reuse across matching builds, overrides, precision, instrumentation
and profiler buffers. Workers verify binary fingerprints and set interrupted
or altered caches aside as `unverified-*`. `--kernel-cache isolated` separates
slots, `campaign` limits reuse to one campaign (otherwise suite or run), and
`transient` uses temporary paths. Check hits with `tt-profile compilation ID`.

### Compare variants of a model

In **New run**, click **+** to duplicate a row and **Options…** to change it.
In **Runs**, right-click a result and choose **Compare with variant**.
The equivalent suite preset uses a `profiles` array:

```json
{
  "version": 1,
  "profiles": [
    {"version": 1, "experiment": "tiny_mlp", "variant": "small", "size": 32},
    {"version": 1, "experiment": "tiny_mlp", "variant": "large", "size": 128}
  ]
}
```

Use one backend per suite. Each model can have one unlabelled row (`MODEL`)
and distinct `MODEL--VARIANT` keys. Labels are case-sensitive, start with a
letter or digit and allow 1–64 ASCII letters, digits, `_` or `-`.

### Rerun models in an existing suite

Select rows in an inactive suite and choose **Rerun in suite** or use
`tt-profile suite --rerun SUITE_ID --models tiny_mlp--small`. The saved settings
and worker cap apply to current code. The latest launched attempt replaces the
current result even after failure. Skipped or unlaunched rows retain prior
results. The exit code covers selected jobs; suite status covers all current
results. **Mixed** flags differing builds or revisions. Right-click for
**Previous attempts** or **Compare with previous attempt**.

### Suite files

Under `output/runs/suites/SUITE_ID/`, `configuration.json` holds the resolved
preset, `build.json` records build identities and `suite.json` tracks progress.
Use `models[KEY].run_id` and `previous` in `suite.json` to find attempts.
Originals (`SUITE_ID:KEY`) live in `models/KEY/`, reruns (`SUITE_ID:KEY@RERUN_ID`)
in `reruns/RERUN_ID/models/KEY/`. Check the [individual manifest](reference.md#experiment-outputs)
for each attempt's provenance. Suite provenance describes the initial capture.

### Screen and confirm inference variants

```bash
uv run tt-profile suite --config benchmarks/presets/resnet18-inference.json \
  --compiler-sweep baseline --no-patches --screen
uv run tt-profile suite --confirm SCREEN_SUITE_ID
```

| TT-Sim inference | Requested workers | Warm-up | Measured | Mode |
|---|---:|---:|---:|---|
| `--screen` | 6 | 1 | 1 | Benchmark |
| `--confirm` | 6 | 1 | 3 | Full |

Explicit worker limits take precedence. Confirmation carries over adaptive
settings and pinned patches. **Confirm fastest variants…** repeats the three
fastest eligible trials per workload and sweep plus a passing `control` if
outside that shortlist. Precision, fidelity, accumulation, input layout and
execution path have separate groups. See [eligibility](campaigns.md#leaderboard).

Use screens to shortlist. Report gains only from matched full traces.
Verify finalists and a separate unpatched reference with one worker each.

### Search compiler settings

Repeat `--compiler-sweep` to share a build and worker pool across independent
searches. Each starts from the original profiles. The label
`BASE--SWEEP--TRIAL` keeps shortlists separate. Use [campaigns](campaigns.md)
for dependent searches and separate builds.

| Sweep | Trials |
|---|---|
| `baseline` | Standard build with D2M off: folding, levels 1 and 2, FX, composites, transpose fusion, constant placement and DRAM saving |
| `stock` | Standard level 2 with all four combinations of Conv + scale and D2M |
| `executor` | Metadata and default TT-XLA execution |
| `precision` | HiFi4, HiFi3 and HiFi2 with FP32 accumulation |
| `input` | NCHW vs host-packed NHWC; account for packing separately |
| `tuning` | Level 2 with `compiler-controls`: activation fusion, layout and buffering choices |
| `combined` | Same build with both buffers and activation fusion; vary layout search, L1 cap, DRAM and constants |
| `convolution` | Add `phase4-controls` to vary blocking, readers, halo placement, sharding and beam width |

### Find the fastest unpatched baseline

Start with the `baseline` screen above. `tt-profile best SCREEN_SUITE_ID`
prints a serial preset from a complete standard sweep. Use a confirmed
[leaderboard preset](campaigns.md#leaderboard) for further tuning. If level 1
wins, keep a separate level 2 reference for controls requiring it. Check
effective [compiler options](reference.md#compiler-settings) in IR and dispatches.

<a id="test-performance-patches"></a>

### Test optional patches

Review [patch categories](../patches/README.md) with `uv run tt-profile patches`.
Use trusted diffs only: builds and workers can execute their code. Select
**Optional patches** in a multi-model TT-Sim setup to inspect and reorder sets.
**Add patch…** imports a diff into the selected category; **Remove** deselects it.

```bash
uv run tt-profile suite --config benchmarks/presets/resnet18-inference.json --no-patches
uv run tt-profile suite --config output/runs/suites/BASELINE_ID/configuration.json \
  --baseline BASELINE_ID --patch compiler-controls --conv-tuning both-buffers
```

Replace `BASELINE_ID` with the first suite ID. Explicit patch flags replace
the preset selection. All models share one isolated build. Invalid diffs or
dirty upstream checkouts stop the build, even with `--allow-dirty`.

Keep the original suite in the store. `patch_snapshot` pins the archived
bytes and hash for retries and reruns. Use the original base revision after
a fix is promoted. For changed patches choose **Duplicate and edit → Use local
files** or specify explicit flags. **Compare operations** shows file hash changes.

## Check the capture

Start with `manifest.json` and `reports/summary.md`. Exit codes: **0** passed,
**1** execution or missing-trace failure, **2** numerical mismatch, **130**
cancelled. Check `logs/worker.log` and `logs/tracy.log` for missing records.
`tt-profile replay RUN_ID` rebuilds reports offline and updates the manifest.
Use export to leave the capture unchanged.

On the pinned Blackhole build, check these per-worker overrides:

- `op_model`: at levels 1 and 2 a copy of `blackhole_P150.yaml` reconciles
  the compiler's 12-column mock grid with the simulator's 13-column descriptor.
- `noc_firmware`: benchmark and full captures use `inputs/brisc.cc` to flush
  profiler buffers before signalling completion. Recapture traces affected by
  dropped traffic or `noc_at_len_be=0`.

Overrides require recognised source hashes. Installed files stay unchanged.

## Archive saved runs

In **Runs**, select inactive runs or model rows and choose **Archive**.
Preview the exact selection before applying it:

```bash
uv run tt-profile archive --superseded --older-than 7d --keep SUITE_ID --dry-run
```

`--superseded` looks for newer matching, fully timed TT-Sim captures passing
the same checks without fallbacks and improving median device span by at
least 5%. Default age: seven days. Standard and patched builds are separate.
Repeat `--keep ID` to protect controls. For explicit IDs, whole suites include
prior attempts; `--models` selects current rows and `--previous-only` selects
older attempts. Repeating the command resumes interrupted cleanup.

**`--yes` permanently removes raw profiles, output tensors and redundant
generated files** after verifying `reports/measurements.zip`. The manifest
records its SHA-256. IDs, checks, history, fixtures, patches, operation and NoC
inspection and exports remain available. Replay and raw tensor comparison
require the discarded files.

## Export a saved run

```bash
uv run tt-explorer-ui RUN_ID --export output/baseline.zip
uv run tt-explorer-ui RUN_ID --step 1 --phase backward --module conv1 --export output/conv1.zip
```

Headless export accepts a run or suite ID. Steps start at zero. Existing
destination ZIPs are overwritten. In Trace Explorer choose **Export** for
all calls or Ctrl+E for filtered calls. See [archive fields](profile-analysis.md#version-1-archive).
