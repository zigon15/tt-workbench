# Capture and export a model profile

If you already have a run ID or directory, skip to [Export a saved run](#export-a-saved-run).
If you have a ZIP, start with [profile analysis](profile-analysis.md).

## Choose a workload

Run from the repository root on Linux x86-64. Install `uv` and run
`uv sync --locked` for the Python 3.12 workspace. CPU captures need no simulator.
For TT-Sim, follow the [Blackhole setup](reference.md#blackhole-simulator-and-tt-xla)
and verify it with `uv run tt-profile smoke`.

| Experiment | `--size` (first is default) | Mode |
|---|---|---|
| `tiny_cnn` | 8, 16, 32 | Native backward by default; `--backward matmul` also available |
| `tiny_mlp` | 128, 32, 64 features | Two linear layers with a hidden width of twice the input |
| `alexnet` | 224 | Full classifier with dropout omitted for repeatable checks |
| `resnet18` | 64, 32, 224 | Native backward by default; training uses two images |
| `residual_cnn` | 16, 8, 32 | Two padded convolutions with a skip connection |
| `encoder_decoder_cnn` | 32, 16, 64 | RGB downsampling, nearest-neighbour upsampling and reconstruction |
| `simple_transformer` | 64, 32, 128 features per token | One pre-norm encoder block with two attention heads over 32 tokens |
| `vit` | 32 | RGB classifier with 4×4 patch embeddings, two encoder blocks, mean pooling and ten logits |

Both transformers use learned positions, explicit self-attention and a GELU
feed-forward network without dropout. The key projection omits its bias:
it would add the same constant to each score in a softmax row. The simple
encoder consumes continuous token features and returns one vector per token.

For inference on any model, select **Inference only** or pass `--forward-only`.

The [registry](../models/src/tt_experiments/__init__.py) also retains
`single_conv` for individual CLI tests and old captures.
Training steps reuse the same inputs, weights and output gradient, clearing
gradients each step. There is no optimizer update.

### Trace ReLU gradients

In **New run → Checks & runtime → ReLU probes**, enter an exact module name
or a shell pattern such as `layer4.*`. Leave blank for ordinary captures.
For example, from the repository root:

```bash
uv run tt-profile run tiny_cnn --backend cpu --steps 1 --probe-relu '*'
uv run tt-profile analyse RUN_ID --probes
```

Probes require native training and, on TT-Sim, the metadata executor. They
support out-of-place `nn.ReLU` modules. The eager CPU reference uses local
autograd hooks. The compiled worker adds graph outputs for the same values
and returns the original outputs to autograd. Repeated calls to one module
are numbered in forward order; backward uses the autograd sequence number.
Missing or ambiguous probes fail the diagnostic. Extra outputs can change
fusion, layout, timing and memory use. Rerun without probes for independent
validation. See [probe metrics](profile-analysis.md#relu-probes).

## Profile a suite

Start from a clean Workbench checkout. TT-Sim also checks the local TT-XLA,
TT-MLIR, TT-Metal and TT-Sim repositories, including submodules. Uncommitted
changes require **Allow dirty working trees for this run** or `--allow-dirty`.
This consent is never loaded from a preset. Review `patches/` before sharing:
the recorded tracked diff can include private edits. Untracked contents are
fingerprinted; keep them separately to reproduce the run.

```bash
uv run tt-profile suite --models tiny_cnn tiny_mlp residual_cnn \
  --backend ttsim --forward-only --noc --warmup 1 --steps 3 --workers 2
uv run tt-profile suite --config output/runs/suites/SUITE_ID/configuration.json
uv run tt-profile suite --rerun SUITE_ID --models tiny_cnn residual_cnn
uv run tt-profile suite --retry SUITE_ID
uv run tt-explorer-ui SUITE_ID --export output/suite.zip
```

Replace `SUITE_ID` with the printed directory name. **New run** opens with
all eight models selected, **Train · native** for each, up to six concurrent workers
and **Continue after failure** enabled. Choose input size, passes and measured
steps for each model. For TT-Sim, **Math fidelity** on the Workload tab lets
each model or variant use **LoFi**, **HiFi2**, **HiFi3** or **HiFi4**.
**Default** keeps the compiler default (currently HiFi4); **TTNN auto** lets
each operation choose. **Compiler → TT-NN → Math fidelity** shows **Mixed**
when selected rows differ. Choose a mode there to apply it to all rows, or
pass `--math-fidelity hifi4` to `tt-profile suite`. [Input precision and FP32
accumulation](reference.md#precision-on-blackhole) are separate settings.
**Save preset** writes a version 1 suite with a `profiles` array of individual
presets. Choose **Compare against** to remember a baseline. Selecting just
one original row for a new run makes a single capture unless you select
optional patches or adaptive workers. Reopening an existing suite
preserves its suite identity and any per-model overrides. The editor lists
fields that differ; changing a shared field applies its new value to the selection.

Each simulator runs in its own process with its own Tracy connection, temporary
files and profiling outputs. The CLI and desktop default to six worker
slots. `--workers auto` uses half the available logical CPUs, capped at six.
The default scheduler checks available RAM once before scheduling, leaves 1 GiB spare
and uses static reservations. One capture can always start. AlexNet and
ResNet-18 training run alone on TT-Sim, including in mixed suites.

On TT-Sim, Tiny CNN, Residual CNN and Encoder-decoder CNN reserve 5 GiB
each for native training. Residual CNN and Encoder-decoder CNN reserve
4 GiB for inference with NoC capture. Other captures of these three models
on TT-Sim reserve 3 GiB each.

ResNet-18 inference reserves 6 GiB per capture, with these exceptions:

| Workload | Reservation |
|---|---:|
| BF16 at 32 or 64 pixels with Conv + scale fusion and CPU constant evaluation | 5 GiB |
| Full trace at 224 pixels without folding or device constant evaluation | 9 GiB |
| Device constant evaluation, any size except 224-pixel full traces | 9 GiB |
| Full trace at 224 pixels with device constant evaluation | 22 GiB |

A 30 GiB budget can admit six 5 GiB workers. Workers can exceed their
reservations. `tt-profile compilation SUITE_ID --json` records the suite
budget (`memory_budget_gib`), each capture's `reservation_gib` and the
highest individual process RSS (`peak_host_rss_bytes`) across its stages.
Exclusive training holds the entire budget. Earlier runs lack reservations.

With multiple slots, TT-Sim starts inference trials with slow constant
preparation first (device evaluation or disabled evaluation), then prioritises
larger inputs and more steps. Smaller trials can use spare slots while a larger
trial waits for RAM. The saved preset order stays unchanged. Use `--workers 1`
to run in preset order for final verification or comparable host timings.
A failure normally leaves other models running. `--fail-fast` skips queued
models after the first unsuccessful result. Cancel one model in the queue
or cancel the whole suite. **Retry
unfinished** creates a fresh suite for failed, mismatched or interrupted work.

Use Ctrl+C for the entire CLI job. From another terminal, request cancellation
of specific queued or running model keys in the same store:

```bash
uv run tt-profile cancel SUITE_ID --models resnet18--infer-64--device-constants
```

Workers run indefinitely by default. Use `--timeout SECONDS` for an explicit
startup, compilation and execution limit or `--no-timeout` to clear a saved
limit. The desktop accepts a blank timeout for unlimited execution. Stage,
elapsed time, last activity and peak host RSS appear during capture. After
five minutes without observed progress or log changes the profiler warns
and continues. A fatal Python signal, native Python process assertion or
LLVM abort logged by the worker ends that capture even if Tracy stalls
during shutdown. Recoverable TT-Metal layout diagnostics do not stop it.
`--json` emits `activity` events. Trace export and shutdown
retain their separate time limits.

### Adaptive workers

Enable **Adaptive workers** in the suite editor, or run:

```bash
uv run tt-profile suite --config benchmarks/presets/resnet18-inference.json \
  --compiler-sweep baseline --screen --adaptive-workers --workers 10 --ram-target 80
```

The default remains static scheduling. Adaptive mode defaults to a cap of
ten workers when the suite has no explicit cap. `--workers auto` uses half
the available logical CPUs up to ten. `--workers 1` stays serial. To clear
adaptive settings from a preset, use `--no-adaptive-workers`.

- Start up to six captures using their full reservations. Sample Linux
  `MemAvailable`, cgroup v2 limits, CPU use, swap activity and memory
  pressure once a second. The target (1–90%, default 80%) is soft. Before
  each launch leave at least 4 GiB and 10% free on the host and within
  each limited cgroup. A single launch can cross the soft target. The
  scheduler waits if the next capture needs more headroom. If no queued
  capture can fit even on an idle machine, it reports a safety margin error.
- Once usage stabilises within 512 MiB for 15 seconds, add one worker at a
  time, waiting 20 seconds between increases. Vacant slots from the initial
  batch can refill sooner within the target. Swap or memory pressure suspends
  admission. Healthy workers keep running. Missing telemetry allows only a
  single worker. Heavy training remains exclusive.
- Allow for future growth using the larger of each new worker's reservation
  and its historical high-water mark plus 10% (at least 512 MiB extra).
  For active workers with two passing matches and a recent anonymous RSS
  sample, use that padded peak, deducting memory already resident. Unknown
  or stale readings retain the full estimate. These are projections; live
  workloads can exceed them. This does not change stored reservations.
  `tt-profile compilation SUITE_ID --json` shows `history_samples` (passing
  matches) and `historical_peak_bytes` (including higher failed attempts).
  Matches require the same model source, build, input size, precision,
  training mode, compiler settings, instrumentation and step counts.

The progress window and **Runs → Campaigns** show live resources and
admission decisions. See [metrics](profile-analysis.md#metric-meanings) for
fields and [campaigns](campaigns.md) for JSON settings and exports.

### CPU fixtures and kernel cache

Matching captures share the CPU fixture and eager results in
`output/cache/fixtures/`. The key covers model and generator sources, PyTorch
build, CPU capability, input shape, seed, precision, backward mode and any
explicit reference tensors. Each run keeps private copies. The fixture worker
verifies file and tensor hashes on reuse and checks explicit references again.
Use `--refresh-fixture` to regenerate both files. Compiler options and patch
sets can reuse the same reference. Every device result is still checked.

Workbench keeps stable runtime paths in `output/cache/runtime/` and shared
TT-Metal artifacts in `output/cache/kernels/`. Only matching builds, runtime
overrides, precision, instrumentation and profiler buffer settings share a
directory. TT-Metal checks recipes and source dependencies and publishes by
atomic rename. Workbench checks binary fingerprints between worker groups.
Interrupted or altered directories are set aside as `unverified-*` for inspection.
Use `--kernel-cache isolated` for per-slot caches. `campaign` scopes reuse to
one campaign (otherwise one suite or run). `transient` also isolates slots and
recreates the old temporary runtime paths for the [controlled comparison](../benchmarks/campaigns/jit-cache-validation.json).

### Screen and confirm inference variants

```bash
uv run tt-profile suite --config benchmarks/presets/resnet18-inference.json \
  --compiler-sweep baseline --no-patches --screen
uv run tt-profile suite --confirm SCREEN_SUITE_ID
```

By default, `--screen` requests six workers, one warm-up and one measured step. It
overrides preset instrumentation and counts; explicit `--workers`, `--warmup`
and `--steps` take precedence. Sweeps without preset instrumentation default
to benchmark mode. To screen manually in **New run**, choose TT-Sim inference,
**Capture mode → Benchmark**, one warm-up and one measured step per row.

`--confirm` starts a fresh full-trace suite. In **Runs**, right-click a
screen and choose **Confirm fastest variants…** to review the same preset.
The profiler selects the three lowest median full-step device spans per
workload and a qualifying `control` variant if it falls outside the top
three. It requires stable sources, matching build and fixtures, complete
timing, default numerical limits, passing checks and zero fallbacks.
Precision, math fidelity, accumulation, input layout and execution path
are grouped separately. The confirmation reuses any pinned patch snapshot,
requests six workers by default and runs one warm-up and three measured steps.
An [adaptive](#adaptive-workers) screen keeps its configured cap and RAM
target for confirmation unless overridden.
Override concurrency with `--workers N`, `--workers auto` or **Concurrent
workers** in the desktop. Use parallel confirmation for device cycles. For
isolated reference verification or comparable host timings run
`uv run tt-profile suite --confirm SCREEN_SUITE_ID --workers 1`.

Report speedups only between matched full captures. Instrumentation changes
kernel code. Repeat any unpatched baseline with the same confirmation
settings, including worker count. Keep `best` for selecting a one-worker
reference preset from a complete stock matrix.

### Search compiler settings

Repeat `--compiler-sweep` to put independent searches in one suite:

```bash
uv run tt-profile suite --config benchmarks/presets/resnet18-inference.json \
  --compiler-sweep executor --compiler-sweep precision --screen
```

Each sweep starts from the same input profiles and uses the same patch set.
This example runs five trials per input (two executor and three precision
trials). The scheduler can start a trial from either sweep whenever a slot
opens. Combined variants use `BASE--SWEEP--TRIAL` names so `--confirm`
keeps each sweep's shortlist and controls separate. Run sweeps requiring
different builds or earlier winners separately. A new compiler sweep requests
six workers even when the starting preset specifies one; pass `--workers`
to set a different limit. Ordinary preset replays keep their saved limit.

The **Maximum performance** button on the Compiler tab requests the native fusion
preset. Use **Reset compiler settings** to return to defaults. Compiler options
also appear in each suite row's editor. See [options and prerequisites](reference.md#compiler-settings).

```bash
uv run tt-profile suite --config benchmarks/presets/resnet18-inference.json \
  --compiler-sweep stock --no-patches --name stock
uv run tt-profile best STOCK_ID > output/best.json
uv run tt-profile suite --config output/best.json --no-patches --name reference
uv run tt-profile suite --config output/runs/suites/REFERENCE_ID/configuration.json \
  --compiler-sweep tuning --patch compiler-controls --name tuning
```

Use the printed suite IDs. A stock sweep tests four level 2 combinations:
neither experimental fusion, Conv + scale only, D2M only, and both. All use
BF16 with explicit HiFi4 and FP32 accumulation. `best` selects the smallest
median measured forward device span per workload with complete timing, a
passing comparison, no CPU fallbacks and stable sources. It fails if a
workload has no qualifying result. Keep the sweep for failed captures too.

The tuning sweep includes the reference settings on the patched build, plus
activation fusion, row-major layouts, a larger candidate count, lower L1
budget and five convolution policies. Some policies only apply to certain
shard layouts. Match the final candidate to a separate reference suite with
identical workload keys. Collect diagnostics separately; check `compiler_artifacts`
in the manifest and `compiler/` in trace ZIPs. Missing files are reported in
the summary. The compiler estimates do not replace measured timing.

### Find the fastest unpatched baseline

Use `baseline` to test the pinned stack first. It keeps D2M off after the
Blackhole grid failures. With BF16, HiFi4 and FP32 accumulation fixed, it
varies native folding, level 1 versus 2, FX fusion, composites, transpose
fusion, constant placement and DRAM saving. A failed variant cannot win.

```bash
uv run tt-profile suite --config benchmarks/presets/resnet18-inference.json \
  --compiler-sweep baseline --no-patches --name baseline-search
uv run tt-profile best SEARCH_ID > output/reference.json
uv run tt-profile suite --config output/reference.json --no-patches --name confirmation
```

`best` accepts the `baseline` and `stock` matrices. It picks the lowest
passing median device span for each input. Confirm the winning presets on
the same stack. These additional sweeps take the confirmed preset via `--config`:

| `--compiler-sweep` | Scope |
|---|---|
| `executor` | Metadata versus default TT-XLA execution. Source attribution can change. |
| `precision` | HiFi4, HiFi3 and HiFi2 with FP32 accumulation. Keep this accuracy trade-off separate from the HiFi4 baseline. |
| `input` | Compare NCHW input with one-time host NHWC packing. See `input_packing.host_ns` in the candidate manifest. Device span excludes this preprocessing. |
| `combined` | Level 2 with `--patch compiler-controls`: activation fusion and both buffers, then vary layout count, L1 cap, row-major search, DRAM saving and constant placement. |
| `convolution` | Level 2 with `--patch compiler-controls --patch phase4-controls`: vary blocking, readers, halo placement, sharding and beam width on top of both buffers and activation fusion. |

Use a separate matched level 2 reference if level 1 wins. For 32×32, the
candidate `residual-guard` may be necessary with native folding. Record
this as a patched result. Check the real shard layouts, block sizes, operator
counts and emitted kernels: a requested option may be ineligible or change
the optimizer's other choices. See [compiler settings](reference.md#compiler-settings).

<a id="test-performance-patches"></a>

### Test optional patches

Use `uv run tt-profile patches` to list the four categories:

| Category | Directory | How it applies |
|---|---|---|
| [Validated fixes](../patches/fixes/README.md) | `patches/fixes/` | Bootstrap applies them to the standard build. |
| [Candidate fixes](../patches/candidates/README.md) | `patches/candidates/` | `--candidate SET` selects a proposed correctness fix. |
| [Performance experiments](../patches/performance/README.md) | `patches/performance/` | `--patch SET` selects an experiment. |
| [Precision patches](../patches/precision/README.md) | `patches/precision/` | `--precision-patch SET` selects optional arithmetic changes. |

In **New run**, select **TT-Sim** and **Select multiple models**, then open
**Optional patches**. Check the sets to apply, inspect their diffs and use
**Move up** or **Move down** to set the order. Choose the category before
**Add patch…** to copy a local Git diff into a new set.
**Remove** clears its selection and keeps the file. Only use trusted patches:
build scripts and workers can execute their code.

The **standard build** includes all [bootstrap correctness fixes](../patches/fixes/README.md).
`--no-patches` keeps those fixes and clears optional patch sets. Selecting
optional patches creates an isolated **patched build** shared by the
entire suite. For an A/B test, run the baseline on the standard build with
all sets cleared. Choose **Duplicate and edit**, select the
patches, and set **Compare against** to the baseline. The CLI equivalent is:

```bash
uv run tt-profile suite --models tiny_cnn resnet18 --backend ttsim \
  --precision bfloat16 --seed 7 --workers 1 --name baseline
uv run tt-profile suite --config output/runs/suites/BASELINE_ID/configuration.json \
  --baseline BASELINE_ID --patch fp32-reload --name candidate
```

Replace `BASELINE_ID` with the first suite's ID. Repeat `--candidate SET`,
`--precision-patch SET` and `--patch SET` in dependency order. `--patch`
accepts any optional category for compatibility. The two category-specific
flags check the selected set. `--precision bfloat16` sets the tensor dtype
independently. Use unique names across all libraries. These flags replace
the preset's ordered `patches` list;
`--no-patches` clears it. The version 1 storage key `performance_patches`
remains readable and is used in saved configurations and build records for
all optional sets. Use only one spelling per suite. The runner validates every diff against
the current clean upstream checkouts, applies the series to an isolated copy
and builds once before starting any worker. `--allow-dirty` can authorize
Workbench changes but cannot override this upstream cleanliness check.
An invalid patch stops the suite before compilation.

The suite archives each set under `patches/candidates/`, `patches/precision/`
or `patches/performance/`.
Earlier suites keep all optional sets under `patches/performance/`. The
suite's `configuration.json` pins the archive with `patch_snapshot`. Retries and
reruns verify and reuse those bytes even if the local library changes.
If an old patch has since become a standard fix, use the original base
revision to reproduce that suite. Start a fresh comparison on the updated
standard build without the promoted set.
Keep the original suite in the run store when reusing its saved configuration.
To test revised files, duplicate the suite and choose **Use local files**
or start a new suite with explicit patch flags. `residual-guard` retains its
original `p2-residual-guard` ID in the hashed manifest to reuse cached builds.
The former `training-forward` candidate included both the TT-MLIR cast fix
and the TT-XLA precision patch. For a new local selection use
`--candidate bf16-roundtrip --precision-patch training-forward` to include
both. Splitting the manifest gives this selection a new identity. A pinned
rerun still uses the original candidate files and hash.
**Runs** shows the selected sets, categories and hash; **Compare operations** lists
file-level hash changes. Check `fixture_sha256`, numerical checks, training
quality and fallbacks before interpreting timing changes.

### Compare variants of a model

In **New run**, click **+** beside a model to add another run with the same
settings. Accept the suggested name or enter a label such as `hifi3`. Choose
the new settings and click **Add run**. Copies appear beside their original.
For example, select HiFi4 for ResNet-18, then add a HiFi3 copy while keeping
the same seed, image size, precision and training mode.

Use **Options…** on either row to change its input precision, execution path
or compiler settings. Input size, passes, measured steps and math fidelity
are editable directly in the table. Clear a checkbox to omit a run, or click
**×** to remove a copy from the setup. Saved results are unaffected.
Shared precision and compiler fields show **Mixed** when the selected rows
differ. Changing one of those fields applies it to all rows and leaves the
other settings alone. The backend is shared across the suite.
Right-click a result in **Runs** and choose **Compare with variant** to compare
two captures of the same model in the suite.

The CLI accepts the same version 1 suite preset. For example, save this as `variants.json`:

```json
{
  "version": 1,
  "profiles": [
    {"version": 1, "experiment": "tiny_mlp", "variant": "small", "size": 32},
    {"version": 1, "experiment": "tiny_mlp", "variant": "large", "size": 128}
  ]
}
```

```bash
uv run tt-profile suite --config variants.json --backend cpu --steps 1
uv run tt-profile suite --rerun SUITE_ID --models tiny_mlp--small
uv run tt-explorer-ui SUITE_ID --export output/variants.zip
```

Each `experiment` can have one unlabelled row and any number of distinct
variants. Names are case-sensitive: use 1–64 ASCII letters, digits, `_` or `-`,
starting with a letter or digit. The suite key is `MODEL--VARIANT` (or `MODEL`
for an unlabelled row). This key identifies the row in `suite.json`, capture
directories, progress events, reruns and history. The manifest keeps the
original `experiment` and the optional `variant` separately. Shared CLI flags
override the corresponding fields in **every** profile.

### Rerun models in an existing suite

Select an inactive suite in **Runs**. In its model table, Ctrl-click individual
rows or Shift-click a range, then click **Rerun in suite**. The CLI equivalent
is `tt-profile suite --rerun SUITE_ID --models MODEL [MODEL ...]`. Both use
the saved settings and worker limit with the current code and compiler.
Use **Duplicate and edit** for different settings or **Run again** for a
separate capture.

The suite keeps its ID, name and unselected results. Once the batch finishes,
each new capture becomes the current attempt, including failures and partial
traces. A skipped model or a cancellation before launch keeps its prior result.
The command exit code covers the selected jobs; the suite status reflects all
current results. Right-click one model to open **Previous attempts** or
**Compare with previous attempt**. **Mixed** indicates different source
revisions or builds among the current results. Hover an attempt for details.

### Suite files

Under `output/runs/suites/<suite-id>/`, `suite.json` tracks progress,
`configuration.json` holds the resolved workload, including queued models, and
`models/<experiment>/manifest.json` holds the original capture. Its ID stays
`SUITE_ID:tiny_cnn`. Reruns store their configuration, logs, patches, build
metadata and captures under `reruns/<rerun-id>/`. Their capture IDs include
`@<rerun-id>`. Use `suite.json` → `models` → `<experiment>` → `run_id` to
find the latest capture and `previous` for earlier attempts, oldest first.
Each manifest records its own provenance; suite-level provenance describes
the initial capture. `build.json` records TT build inputs and binary hashes.
Scripts reading older suites should use `suite.json` → `models` for statuses
and each model manifest for benchmarks. New captures omit the redundant
`results.json` and `provenance.json` files.
If source state changes during capture, the results are flagged and excluded
from regression decisions.

## Capture from Trace Explorer

From the workspace root, run `uv run tt-explorer-ui`. Choose **New run**
(Ctrl+N), even with no saved runs. New profiles start with **TT-Sim** and
**Capture mode → Full**. Select **CPU** for a local run without the simulator.
For a single model, clear **Select multiple models**. Either generate an eager
CPU reference in this run or reuse a completed CPU capture. The latter fixes
the fixture, seed, shape and training/inference mode.
Select **Compiler** for TT options and **Checks & runtime** for tolerances,
the optional worker timeout and device profiler buffer size.

In **New profile** and **Duplicate and edit**, hover over **Backward path**
to see which gradients `matmul` rewrites and when it can bypass a TT-Sim
kernel limitation. Other tooltips explain compiler trade-offs, disabled
settings and how the profiler checks numerical errors.

**Compiler default** omits the override;
**Off** explicitly disables an option. Use **Reset** beside an edited setting
or **Reset compiler settings** to restore all compiler defaults and the
metadata execution path. Both keep your workload and numerical limits intact.

**Save preset** and **Load preset** use versioned JSON. To reuse the same choices
in a terminal, pass the saved file to `tt-profile run --config` or
`tt-profile suite --config`. **Run profile** closes the current
trace and opens a capture screen. The previous run remains on disk. The bar
at the top animates during startup and the first pass, which can include
compilation. It then counts completed passes. Training has two passes per
step and inference has one.

Live worker and Tracy logs fill the rest of the window. Turn off **Auto-scroll**
to read earlier lines. **Copy** copies the selection or the displayed log.
**Clear** only clears the display. The viewer keeps the latest 5,000 lines
and may skip large bursts. Full logs remain in the run's `logs/` folder.
**Cancel capture** stops the worker. After cancellation or execution failure,
the logs stay visible. Choose **Open partial trace** if a run was saved, or
**← Runs** to return to the dashboard.

Completion opens the captured run. Numerical mismatches also open **Checks**.
The status beside the backend and precision describes the open run. Green means all tensor
checks passed, amber means at least one failed, red means execution failed,
and gray means cancellation or no checks. Hover for the first mismatch or
failure reason. Click the status to open **Checks**.
Right-click a dashboard run or model for **View configuration**, **Run again**
or **Duplicate and edit**. **Run again** submits the saved settings directly.
**Duplicate and edit** opens the editor. Both use the currently installed model
code and runtime.

Captures require `tt-profiler` in the viewer's Python environment. The standalone
viewer supports offline viewing, export and comparison. Opening the editor
loads static options; source and build checks begin when you submit. If the
checkout is dirty, you can approve saving local changes for this run only.
`--output DIR` selects the run store for both browsing and new captures.

## Reuse a preset in the CLI

Pass `manifest.json` directly to `--config` or use **Save preset** in the editor.
Version 2 manifests store resolved settings once, with `warmup_steps`, `measured_steps`
and `total_steps`. The preset and CLI still use `steps` for measured steps and
`warmup` for extra steps. Version 1 manifests and presets remain readable.
Remove `tt_python` from older presets to use the local source build.
Reference paths may need updating after a move.

```bash
uv run tt-profile run --config /path/to/run/manifest.json --steps 3
uv run tt-profile run single_conv --backend ttsim --forward-only --steps 1 \
  --optimization-level 0 --math-fidelity hifi4 --no-fx-fusion
```

Explicit flags override preset fields. A minimal preset is
`{"version":1,"experiment":"single_conv","backend":"cpu","steps":1}`.
Use underscore keys for hyphenated flags and `"backward":"none"` for
inference. Omit `seed` and `size` when supplying `reference`.
See [compiler settings](reference.md#compiler-settings) for the available controls.

On the pinned Blackhole stack, levels 1 and 2 use a compiler mock board.
Its default 12-column grid conflicts with the simulator's 13-column system
descriptor. For the verified source files and simulator pair the profiler gives the
compiler a per-worker copy of `blackhole_P150.yaml` with one column harvested.
The simulator, installed files and level 0 are unchanged. The run records
`op_model` in the manifest and the descriptor under `inputs/`. Other builds
with different descriptor hashes keep their own descriptors.

## Capture a reproducible pair

First generate a CPU reference. Each invocation prints `Run:` followed by a
unique directory under `output/runs/single/`. Replace `CPU_RUN_ID` and
`TT_RUN_ID` below with the corresponding directory basenames or full paths.
Use explicit IDs when multiple agents are capturing runs.

```bash
uv run tt-profile run tiny_cnn --backend cpu --seed 7 --size 8 --steps 2
uv run tt-profile run tiny_cnn --backend ttsim --reference CPU_RUN_ID \
  --steps 2 --backward matmul --noc
```

`--reference` reuses the fixture, seed and size and defaults to the reference
step count. Omit `--seed` and `--size` on that command. Match the step count
and training/inference mode for comparisons. The CPU defaults to FP32 and
TT-Sim to BF16. Each capture computes its eager CPU reference at the selected
precision. **Checks** shows the precision used for the reference.
`--noc` records transfers and core activity and adds instrumentation overhead.
Keep this setting consistent across performance comparisons.

The example uses `--backward matmul` for the supported 1×1 convolution
gradients because native backward can fail on the pinned stack. Record the
choice: it changes the work being measured. See [backward paths and numerical
gates](reference.md#backward-path-and-numerical-gates).

For ResNet-18 inference, use the CPU ID from this pair:

```bash
uv run tt-profile run resnet18 --backend cpu --precision bfloat16 --size 64 --steps 1 --forward-only
uv run tt-profile run resnet18 --backend ttsim --reference CPU_RUN_ID --steps 1 --noc
```

For a ResNet-18 training capture, keep **Native** under **Backward path** or run:

```bash
uv run tt-profile run resnet18 --backend cpu --steps 1
```

The 64×64 default keeps 2×2 feature maps in the last stage. Training uses two
images, giving BatchNorm eight values per channel. At `--size 32` only two
values remain per channel, so small rounding differences can cause large
gradient changes. Inference keeps a batch of one. A CPU reference
selects the matching mode automatically. The `matmul` rewrite only supports
the smaller CNN fixtures. Native ResNet-18 backward on TT-Sim is experimental.
Existing presets keep their explicit time limits unless overridden.

## Check the capture

Read `manifest.json` and `reports/summary.md` in the printed directory.
For `tt-profile run`, exit **0** means the checks passed, **1** indicates an
execution failure or missing events, and **2** means a numerical mismatch.
The TinyCNN BF16 example can exit 2. Preserve the run for diagnosis and
report the failed checks before drawing performance conclusions.

For Benchmark and Full on the pinned Blackhole simulator and compatible source build, the profiler
uses a per-worker copy of `inputs/brisc.cc` and a separate TT-Metal cache. The firmware
signals host completion after flushing the profiler buffers. Earlier captures
could lose traffic or stop with `noc_at_len_be=0` if the host reset those
buffers during a write. Recapture affected runs to recover complete records.
Check `manifest.json` → `noc_firmware` for the original and patched hashes.
Other firmware hashes keep their original implementation. Unset
`TT_METAL_RUNTIME_ROOT` and `TT_PJRT_PLUGIN_DIR` for managed captures.

- Inspect `logs/worker.log` for execution errors and `logs/tracy.log` for
  missing device records. See the [run directory layout](reference.md#experiment-outputs).
- `uv run tt-profile compare CPU_RUN_ID TT_RUN_ID` checks tensor agreement.
- `uv run tt-profile replay TT_RUN_ID` rebuilds the saved profiler reports
  offline. Export directly when the saved run should remain unchanged.

## Archive saved runs

In **Runs**, right-click one or more inactive runs or suites and choose
**Archive**. Review the size estimate and list of captures before confirming.
The **Storage** column and **Archived** / **Unarchived** filters include
partly archived suites in both filters. Right-click model rows to archive
just those current captures. **Archive previous attempts** keeps the latest
results in full.

```bash
uv run tt-profile archive RUN_ID SUITE_ID --dry-run
uv run tt-profile archive RUN_ID SUITE_ID --yes
uv run tt-profile archive SUITE_ID --models resnet18--infer-64 --yes
uv run tt-profile archive SUITE_ID:resnet18--infer-64@RERUN_ID --yes
uv run tt-profile archive SUITE_ID --previous-only --yes
uv run tt-profile archive --superseded --older-than 7d --keep SUITE_ID --dry-run
```

Use IDs in the selected `--output` store. The CLI previews by default.
`--yes` permanently removes raw device and host profiler files, saved output
tensors and redundant generated artefacts after verifying the compact
snapshot. A whole suite includes earlier attempts. `--models` selects current
captures unless combined with `--previous-only`. Repeating Archive resumes
interrupted cleanup and skips completed archives.

Runs keep their IDs, checks, gradient statistics, histories, compiler settings,
patches and CPU reference fixtures. Trace Explorer can still compare operations,
filter calls, inspect NoC traffic and export results. Repeating the workload
creates a fresh capture. `tt-profile replay` and raw tensor `compare` require
the discarded files.

`--superseded` selects older TT-Sim results only when a newer matching full
trace improves median full-step device span by at least 5%. The default age is
seven days. The policy checks fixture, model, mode, precision, instrumentation,
timing coverage, numerical checks, training quality and fallbacks. Captures
from standard and patched builds are considered separately. Review every
suggestion and use `--keep ID` repeatedly to exclude extra controls before
adding `--yes`.

## Export a saved run

```bash
uv run tt-explorer-ui TT_RUN_ID --export output/baseline.zip
uv run tt-explorer-ui TT_RUN_ID --step 1 --phase backward --module conv1 \
  --export output/conv1-backward.zip
```

The first command exports the entire run without a display. The second
selects TinyCNN's `conv1` backward calls in the second step (steps start at
zero). CPU runs use the same exporter. Choose a different filename for each
candidate: an existing ZIP at the destination is replaced.

On a desktop, `uv run tt-explorer-ui TT_RUN_ID --view performance` opens
the sortable groups. **Export** offers the whole run or the current filters,
including search. **Ctrl+E** exports the filtered calls from any view.
See [profile analysis](profile-analysis.md) for file formats and metric definitions.
