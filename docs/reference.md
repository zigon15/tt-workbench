# TT Workbench reference

For a first capture, see [Projects](../projects/README.md). Run all commands
below from the repository root.

- [Workspace](#workspace) and [run files](#experiment-outputs)
- [Profiler](#run-the-profiler) and [Trace Explorer](#trace-explorer)
- [Upstream sources](#get-the-source), [Blackhole simulator](#blackhole-simulator-and-tt-xla)
  and [Ubuntu source build](#ubuntu-2404-source-build)

## Workspace

Each project and package has its own `pyproject.toml` and uses `uv_build`.
The [uv workspace](../pyproject.toml) shares one `uv.lock`. TT-XLA uses the
[standard revisions](../revisions.lock). The experimental
[TT-Crank frontend](crank.md) uses a separate source tree and environment.

| Member | Purpose |
|---|---|
| [Profiler](../projects/profiler/) | `tt-profile` captures training and inference, compares tensors and rebuilds reports. |
| [Trace Explorer](../projects/trace-explorer/) | `tt-explorer-ui` opens and compares saved runs in PySide6 and can call the profiler API on a background thread. |
| [tt-trace](../packages/tt-trace/) | Run formats, source attribution, IR indexing, Tracy readers, NoC accounting and benchmark measurements. |
| [tt-topology](../packages/tt-topology/) | Physical tile coordinates, DRAM endpoints and directional routing. |
| [tt-memory](../packages/tt-memory/) | Logical and padded tensor sizes, buffer lifetimes and peak usage. |
| [Models](../models/README.md) | `tt-experiments` provides the model registry, input shapes, supported passes, capture policies and lazy model construction. |

The [benchmarks directory](../benchmarks/README.md) contains the JSON suite
presets and campaigns that run these models through the profiler.

The [profiler roadmap](roadmaps/tenstorrent-profiler-roadmap.md) starts with
two identical-shaped convolutions. A future placement project can use
`tt_topology.payload_route` to score candidate core assignments and `tt_memory`
to check their memory requirements. Placement optimisation is still planned.

### Local files

Run commands from the workspace root. Git ignores `output/` and the shared
uv environment in `.venv/`. Tools create directories as needed.

| Under `output/` | Contents |
|---|---|
| `upstream/` | Locked Git checkouts, submodules and their in-tree builds |
| `toolchains/` | TT-Sim, Tracy binaries, TT-XLA environment, LLVM and container home |
| `downloads/` | Downloaded archives such as SFPI |
| `build/` | PyInstaller and Tracy build intermediates |
| `dist/` | Standalone viewer, Python wheels and source distributions |
| `runs/` | Experiment inputs, traces, reports and smoke tests |
| `logs/` | Workspace build logs, e.g. `bash scripts/build_tracy.sh >output/logs/tracy.log 2>&1` after bootstrap |
| `cache/` | pytest, Ruff and Python bytecode caches |

Python normally writes `__pycache__/` beside imported modules. To keep bytecode
under `output/` for the current shell, run this from the workspace root:

```bash
export PYTHONPYCACHEPREFIX="$PWD/output/cache/python"
```

`scripts/stack.sh` sets this automatically for profiler runs in Podman.

To clear build intermediates and caches after builds finish, remove just
`output/build/` and `output/cache/`. Installed tools, distributions, runs and
clones are separate. **Avoid deleting `output/` wholesale**: it may contain
local changes in upstream repositories and captures you want to keep.

## Run the profiler

On Linux x86-64, install [uv](https://docs.astral.sh/uv/) and run from the
workspace root. The CPU path uses Python 3.12 and PyTorch 2.11.0+cpu. It works
without the upstream repositories or a Tenstorrent card.

```bash
uv sync --locked
uv run tt-profile                         # command help
uv run tt-profile run single_conv --backend cpu
uv run tt-profile run tiny_cnn --backend cpu --seed 7 --steps 2 --size 8
uv run tt-explorer-ui                     # open the Runs dashboard
```

`uv run python -m profiler` is equivalent to `uv run tt-profile`. Commands
with explicit arguments also work in scripts. Each run prints a unique run
directory. Use its basename or full path with `--reference`, `compare` and
`replay`. Supply `--output DIR` to replace the default run store (`output/runs/`).

```bash
uv run tt-profile run --help
uv run tt-profile compare CPU_RUN_ID CANDIDATE_RUN_ID
uv run tt-profile replay RUN_ID
uv run pytest -q
```

The eager CPU reference runs in the selected precision. A BF16 capture checks
only against eager BF16, including when `--reference` supplies a fixture from
an FP32 run. The saved weights, input and random output gradient keep their
original precision and fingerprint. `manifest.json` records `reference_precision`;
older runs used FP32 and `replay` keeps their saved reference.

For training, there is no optimiser update. Each step clears gradients and
uses the same fixture. The CPU worker runs the AOTAutograd graphs through an
FX interpreter and records actual node calls. `compare` checks that the
experiment, step count and input fingerprint match. `replay` rebuilds the
report from saved data and requires no accelerator or XLA installation.

### Python API

The CLI and desktop use the same [profiler API](../projects/profiler/src/profiler/api.py).
From the workspace environment, run a capture synchronously:

```python
from profiler.api import Cancellation, ProfileRequest, run_profile

request = ProfileRequest(experiment="tiny_mlp", backend="cpu", steps=2, backward="none")
token = Cancellation()
result = run_profile(request, on_progress=print, cancelled=token)
print(result.status, result.path)
```

`run_profile` also accepts a version 1 preset, a suite configuration or a saved
manifest. `resolve_job` validates the request without starting a build or a worker.
For [in-suite reruns](profile-capture.md#rerun-models-in-an-existing-suite),
import `SuiteRerun` from `profiler.api` and call
`run_profile(SuiteRerun(suite_id, ("tiny_cnn", "tiny_mlp")))`.
The suite must be inactive and belong to the specified output store.
Use `variant` on a profile to distinguish repeated models. For example,
`SuiteRerun(suite_id, ("resnet18--fp32",))` targets the `fp32` variant.
See [suite variants](profile-capture.md#compare-variants-of-a-model).
`catalog()` returns static metadata without loading PyTorch or inspecting the stack.
The desktop starts a `QThread` and forwards typed callbacks through Qt signals.
Suite callbacks may run concurrently. Call `token.cancel()` from another thread
to stop the whole capture, or `token.cancel("tiny_mlp")` for one model.
The CLI converts events to text or newline-delimited JSON for scripts.

Invalid requests and unapproved source changes raise an exception before creating
a run. `DirtySources` permits a caller to confirm and retry with `allow_dirty=True`.
Once started, a job returns a result with `code` 0 (completed), 1 (failed),
2 (numerical mismatch) or 130 (cancelled). Separate host processes handle eager
fixtures and tensor comparison. CPU execution uses a host worker; TT-Sim uses a
Podman worker. The GUI process never loads tensor files.

### Adding a model

Put its implementation in `models/src/tt_experiments/` and register a
`ModelSpec` in the [catalogue](../models/src/tt_experiments/__init__.py).
Set `channels` for image inputs; vector models take the feature count in their
constructor. The first size and backward path are the defaults. Use `CapturePolicy`
for memory reservations, profiler buffers and training warnings. Set
`serial_training=True` for heavy TT-Sim training and `device_constants_gib`
for a separate reservation when constant evaluation runs on the device.

### Compiler settings

`tt-profile options` prints the model registry, defaults, allowed values and
compiler controls as JSON. Capture checks the requested backend and PJRT option
keys once the source build is ready. A graph or runtime can still
reject an option. `tt-profile run --json` streams one JSON event per line on
stdout (`progress`, `run`, `error`, `report`); check the process exit status and
stderr too. The `run` event contains the absolute directory in `path`.

The following TT-Sim flags have the same names in presets with underscores.
Omit an optimization to preserve compiler defaults. Boolean controls accept
both `--flag` and `--no-flag`. Hover over the corresponding desktop controls
for explanations.

| Option | Effect |
|---|---|
| `--fx-fusion`, `--composite-ops` | Control TT's PyTorch FX fusion passes and composite operation handling. Fusion can change source attribution. |
| `--aot-autograd`, `--lazy-execution` | TT-XLA defaults to AOTAutograd on and lazy execution off. Workbench permits disabling AOTAutograd for inference and enabling lazy execution for metadata-mode inference. |
| `--const-eval-inputs-to-system-memory` | TT-MLIR defaults to moving constant function inputs to system memory when constant evaluation is enabled. |
| `--weight-dtype bfp_bf8/bfp_bf4` | Experimental block float weights on eligible matrix operations for BF16 inference. Omit for unchanged precision. |
| `--optimization-level 0/1/2` | Select baseline, optimizer with convolution weight preparation, or additional memory layout optimization. |
| `--maximum-performance` | Try the native level 2 preset with HiFi4, FP32 accumulation, FX fusion, composites, CPU constant evaluation, transpose/matmul, Conv + scale and D2M fusion. Explicit flags override it. This is a candidate; verify speed and checks. |
| `--conv-multiply-fusion` | Enable TT-XLA's experimental convolution scale folding and inference BatchNorm decomposition. TT-XLA defaults this off even at level 2. |
| `--d2m-fusion` | Compile eligible elementwise groups together (level 1 or 2). |
| `--compiler-perf-metrics` | Save compiler estimates under `reports/compiler/estimates_*.json`. Compare measured cycles separately. |
| `--eltwise-activation-fusion` | With `--patch compiler-controls`, fuse unary activations into binary operations. |
| `--optimizer-decision-trace` | With `--patch compiler-controls` at level 1 or 2, record per-graph layout decisions under `reports/compiler/decisions/`. |
| `--row-major-layouts`, `--max-legal-layouts`, `--l1-usage-percent` | With `--patch compiler-controls` at level 2, vary row-major candidates, search breadth (default 64), and L1 budget (default 95%). |
| `--conv-tuning` | With `--patch compiler-controls` at level 2, choose `act-buffer`, `weights-buffer`, `both-buffers`, `full-inner` (block shards) or `reuse` (height shards). Check the actual dispatch attributes. |
| `--const-eval`, `--const-eval-cpu` | Evaluate constant subgraphs ahead of time and choose whether to run them on CPU. Omit CPU placement when constant evaluation is off. |
| `--permute-matmul-fusion`, `--dram-saving` | Experimental transpose fusion and DRAM memory management. |
| `--math-fidelity` | `lofi`, `hifi2`, `hifi3`, `hifi4` or `ttnn_default` (let each operation choose). Check accuracy after changing this. |
| `--fp32-acc` | Request FP32 destination accumulation; `--no-fp32-acc` explicitly disables it. |
| `--profiler-program-support-count N` | Override the device profiler program buffer count in benchmark or full mode. |
| `--nhwc-input` | For image inference, pack the fixture on the host and restore the logical NCHW order inside the graph. The manifest records the one-time packing cost separately. |
| `--conv-full-inner` | Combine full reduction depth on block shards with double buffering. |
| `--conv-block-height`, `--conv-width-divisor` | Request block heights of 32/64/128/256 or width divisors of 1/2/4. Width division requires compatible width shards. |
| `--conv-split-reader`, `--conv-halo-reallocation` | Override height-sharded reader splitting or halo reallocation. Omit to keep kernel defaults. |
| `--conv-shards` | Prefer `block`, `height` or `width` among legal layouts, or use `auto-grid` to rank by estimated tile work per core and reshard cost. |
| `--optimizer-beam` | Keep 4, 8, 16 or 32 layout candidates per operation. The default is 8. |

The convolution controls following `--nhwc-input` and `--optimizer-beam`
require level 2 and `--patch compiler-controls --patch phase4-controls`, in
that order. See [baseline and tuning sweeps](profile-capture.md#find-the-fastest-unpatched-baseline).

### Precision on Blackhole

| Control | Choices | What it changes |
|---|---|---|
| `--precision` | `bfloat16` (TT-Sim default), `float32` (CPU default) | Model parameters and input tensors, including the eager reference. Individual operations can impose additional dtype constraints. |
| `--math-fidelity` | `lofi`, `hifi2`, `hifi3`, `hifi4` | One, two, three or four matrix multiply phases. `ttnn_default` delegates to the operation. |
| `--fp32-acc` / `--no-fp32-acc` | On or off | Destination register precision during accumulation. Storage and reload of intermediate results also depend on the kernel. |

At level 0 the pinned compiler requests HiFi4 and FP32 destination accumulation.
At levels 1 and 2 omitted settings delegate to the operation. Set both explicitly
for a matched comparison. The matrix engine aligns products in groups of eight.
Rounding there can change a result even when the accumulator is FP32.
The [vector engine](https://github.com/tenstorrent/tt-metal/blob/d04395ed862b4c65eb6877000c40200f456cb74e/docs/source/tt-metalium/tt_metal/advanced_topics/fp32_accuracy.rst)
can do FP32 arithmetic independently of matrix fidelity.

At the [TTNN matmul API](https://github.com/tenstorrent/tt-metal/blob/d04395ed862b4c65eb6877000c40200f456cb74e/ttnn/cpp/ttnn/operations/matmul/matmul_nanobind.cpp#L775),
`bfloat8_b` and `bfloat4_b` are block floating-point formats with shared
exponents. Workbench does not expose these as model-wide precision choices.

### ResNet-18 inference

`resnet18` uses seeded random weights and a 1,000-class classifier.
It defaults to native backward. `--size` accepts
64 (default), 32 or 224. The smaller images keep the same stem and eight
residual blocks, but change the spatial workload and core participation.
Use `--forward-only` to run one RGB image in evaluation mode without gradients.

For training, keep **Native** or pass `--backward native`. A batch of
two gives the final BatchNorm layers eight values per channel at 64×64.
At 32×32 they have only two, making gradients sensitive to rounding. Each step
checks logits, the input gradient and all 62 parameter gradients against eager
CPU results at the selected precision. The saved fixture retains the initial
BatchNorm buffers. No optimizer step is performed. Use CPU for validation;
TT-Sim training is experimental.

```bash
uv run tt-profile run resnet18 --backend cpu --precision bfloat16 --size 64 --steps 1 --forward-only
# After simulator setup, use the CPU run ID printed above:
uv run tt-profile run resnet18 --backend ttsim --reference CPU_RUN_ID --steps 1 --noc
uv run tt-explorer-ui TT_RUN_ID --view chip
```

Choose **Core utilization · %** in the timeline menu. Search for `layer3.0`
to see a residual block and its projection shortcut, or filter by an exact
layer such as `layer3.0.conv1`. The percentage counts Tensix cores with
recorded activity per dispatch. CPU runs have no device activity.

ResNet-18 NoC captures request a larger TT-Metal profiler buffer
(`TT_METAL_PROFILER_PROGRAM_SUPPORT_COUNT=8000` unless already set).
On the pinned Blackhole stack the [NoC firmware overlay](profile-capture.md#check-the-capture)
lets the last classifier dispatch finish writing its markers before the host
reads them. Check `reports/summary.md` for dispatch coverage. Treat core counts
from partial traces as lower bounds.

### Run one project independently

From the repository root, use `--package` to select just one member. For
example, the first command installs no PyTorch dependencies and the second
requires no Qt libraries.

```bash
uv run --locked --isolated --no-dev --package tt-trace-explorer tt-explorer-ui /path/to/run
uv run --locked --isolated --no-dev --package tt-profiler tt-profile run tiny_cnn
```

`uv run tt-profile build packages` builds distributions for all members in
`output/dist/` (equivalent to `uv build --all-packages --out-dir output/dist`). The
workspace integration tests live in `tests/`, with component tests beside
their project or package.

## Trace Explorer

Launch the viewer on the host with `tt-explorer-ui`.

```bash
uv run tt-explorer-ui
uv run tt-explorer-ui RUN_ID --step 1 --phase backward --module conv1
uv run tt-explorer-ui /path/to/run --view chip
```

![A PyTorch convolution traced through TT-XLA, compiler IR and device kernels](images/operation-path.png)

The viewer reads saved JSON, CSV and source files without executing a model.
Choose a run on the dashboard or use **Open folder** (**Ctrl+O**) to open a
run or suite. **← Runs** returns from a trace to the selected model, keeping
the dashboard filters, baseline and scroll position. **Ctrl+N** starts a new
profile from either view.

On **Runs**, right-click a row to compare, rename, edit its description,
open its folder, copy an ID or Git commit, rerun or export. Renaming keeps the
original folder, run ID and capture preset. Right-click an individual model
in the results table to open, compare, rerun or export that trace.
**View configuration** is available by right-clicking a run, suite, model or
the title of an open trace. Use **Compare operations** on the trace title to
apply current trace filters to a baseline.

Use **Ctrl** or **Shift** to select multiple runs. **Delete** or the context
menu opens a confirmation with disk usage and warnings about baselines and
references from other saved runs. Deletion permanently removes the selected
folders, including every model in a suite. Active runs, linked folders and
folders outside the selected run store cannot be deleted from the dashboard.

The header keeps stepping, step/pass/layer filters and search together,
wrapping to a second row when space is tight. Use **Left/Right** to step through operations,
**Home/End** to jump, and **Ctrl+F** to find a kernel, layer or dispatch ID.
Runs with NoC data open with **NoCs · payload rate**, **Compute · MOp** and
**Data transfer · bytes**. Other runs open with **Compute · MOp**.
Use the chart dropdown to check one or more metrics. Each chart has its own
vertical scale. Click or drag across any chart to select the same operation
in all of them. Scroll the timeline panel to reach additional charts.
The [Performance pane](profile-analysis.md#timeline-performance-pane) on the
right summarizes all matching calls. Drag the vertical divider to resize
it. The viewer remembers the width for each layout. When space is tight,
hover over a chart value to see the full legend. Hover over a pane metric
to see its definition and coverage. `*` marks a partial measurement and
`—` means the value is unavailable.
Blue guides mark training steps across the charts. Click a **Step** label
to jump to the first visible operation in that step. In **Cycles** mode
the guide uses the first visible operation with a recorded start.

**Steps** gives every operation equal width in execution order. **Cycles**
positions operations by simulated cycles since reset, preserving gaps.
Width spans the earliest kernel start through the latest kernel end across
all cores and RISCs in a dispatch. Hover for exact counts, or open **Details**.
An amber dashed line marks an incomplete dispatch with a known start.
Operations without a start remain selectable in **Operations**.

The viewer remembers your axis choice. It defaults to **Cycles** when the
selection has usable timing from `traces/metal/.logs/profile_log_device.csv`.
Selections without complete intervals, with overlapping or out-of-order
dispatches, or spanning multiple devices use **Steps**. These are simulator
counts; hardware performance requires a separate measurement.

Available per-operation metrics include:

- **Compute · MOp:** estimated millions of logical operations per call.
  A multiply-add counts as two operations. Matrix products and convolutions
  use logical tensor shapes. Supported elementwise operations count once per
  element, and pure layout changes have zero arithmetic work. Gaps indicate
  unknown operations or missing shapes. Padding and fused extras are excluded.
- **Data transfer · bytes:** recorded NoC payload per dispatch, split into
  reads and writes. Multicast payload counts once per command.
- **Core utilization · %:** distinct Tensix cores with recorded activity divided
  by all Tensix cores in the topology. This measures core participation;
  the trace does not establish how busy the math units were.
- **Duration**, **Throughput** and **Dispatch gap:** simulated cycles, estimated
  logical operations per cycle and cycles since the preceding dispatch ended on
  the same device. Filtering preserves the original neighbors. Missing or
  overlapping boundaries leave the gap unavailable.
- **Intensity** divides logical operations by recorded NoC payload bytes.
  **Busiest link** shows the highest modeled hop rate per dispatch.
- **Padding overhead** measures extra tensor bytes relative to logical I/O.
  **Tracked live bytes** sums recorded allocation pools at each dispatch.

Transfer and core utilization require a run with recorded NoC data.

Choose **Single**, **Side by side**, **Stacked** or **2 × 2 grid** from the
header. Pick a view independently in each pane. For example, put **Chip / NoC**
in both panes and select **NoC 0** on the left and **NoC 1** on the right.
The panes share the run and selected operation. Each has its own zoom, filters,
pins, graph file and source selector. The inspector and pinned-link chart
follow the last chip pane you used. Hover over an **Op path** or **Chip / NoC**
option to see its explanation before selecting it. The **?** beside chip zoom
shows the legend and navigation controls. Drag dividers to resize panes.
The viewer remembers layout and pane settings between sessions. A wide
window with a chip capture starts with **Op path** and **Chip / NoC** side
by side on first use. `--view` opens the requested view on its own.

The three buttons at the top right toggle **Operations** (**Ctrl+1**),
**Inspector** (**Ctrl+2**) and the **timeline** (**Ctrl+3**). Drag the panel
dividers to resize them. The viewer remembers panel sizes and visibility
separately for each window width range, so snapping to half-screen preserves
your wider layout. Below 900 pixels, only one sidebar opens at a time. Below
700 pixels wide, it replaces the workspace until you press **Esc** or select
an operation. The timeline hides when the window is under 700 pixels tall.

To build the standalone Linux viewer from this workspace, run:

```bash
uv run tt-profile build viewer
./output/dist/trace-explorer
./output/dist/trace-explorer RUN_ID --view chip --screenshot output/noc.png
```

The executable includes PySide6 and the offline readers. It opens saved runs
without a Python environment, PyTorch or a simulator. It looks for `output/runs/`
and optional TT-Metal kernel sources relative to the launch directory.
Pass a run directory or `--output DIR` to browse captures elsewhere.
`--screenshot FILE` saves a PNG and exits after rendering.

### Performance and export

```bash
uv run tt-explorer-ui RUN_ID --view performance
uv run tt-explorer-ui RUN_ID --export output/stats.zip
uv run tt-explorer-ui RUN_ID --step 1 --phase backward --module conv1 --export output/conv1.zip
```

Use **Performance** to rank calls by step, pass, layer, operation or kernel.
Expand a group or click an observation to select a call across panes. The
coverage counts show how many calls contributed to each total. Cycle shares
use summed complete dispatch spans, which can overlap. Kernel groups include
the entire dispatch for each participating kernel. Avoid summing these rows.

**Export** saves the entire run or the calls matching the step, pass, layer
and search filters. **Ctrl+E** exports matching calls from any view. The
`--export` command runs without a display. The ZIP contains `summary.md`,
`report.json`, `dataflow.json` and CSV tables for groups, calls, tensors,
transfers, modeled links and memory allocations. Join calls by `event_id`.
Unknown values are blank in CSV and `null` in JSON. Filtered exports retain
run metadata, graph definitions, whole-pass host timings and run memory peaks;
allocation rows include buffers live at the selected timestamps.

### Op path

New panes start in **Model** scope. Read down from the model to a step and
pass, then from a PyTorch layer to its recorded calls and kernels. For example,
TinyCNN's forward pass shows `conv1`, `relu` and `conv2`. The `×` count
includes only matching CPU calls or device dispatches. Calls without a layer
stay in separate generated or unresolved blocks.

Click a layer to highlight its calls. Choose **Layer** to focus on the selected
layer within one step and pass, **Operation** for one call or **Model** to
return to all filtered calls. Each pane remembers its scope and offers three views:

- **Layered graph** follows each layer through compiler stages and runtime
  calls to device dispatches and kernels.
  Select a block to highlight its related calls. Dashed connections indicate
  shared source markers across compiler stages. The filter button toggles rows.
- **Flame graph** groups calls by layer. Width represents call count.
  Kernel slots split the parent width equally (C = compute, D = data movement).
- **Execution timeline** aligns layers, runtime operations, dispatches and
  kernels in recorded order. Each column represents one event, independent of
  duration. Interleaved layers can appear more than once. Click a layer to
  highlight all its blocks in that pass. The numbers match the operations list.

Drag to pan and use Ctrl+wheel to zoom. Double-click a stage for its source,
or click a kernel to open its C++ file. Local TT-Metal sources may differ
from the revision used for an archived capture.

TT-NN call names come from `logs/runtime.log` when the complete ordered
location sequence matches the trace. Without a match, the viewer shows
runtime indices or unresolved records. Static TT-NN IR sites can share a
marker and are displayed separately.

### Other views

- **Data flow:** select an FX, AOT or MLIR graph. The arrows use recorded inputs
  or local SSA operands. Scroll to pan, Ctrl+wheel to zoom, and select a node
  to inspect its source. Missing provenance stays unresolved.
- **Memory chart:** compare logical and padded tensor sizes, including input and
  output views. TT-Metal buffer lifetimes are recorded separately in
  `traces/allocations.csv` by the `tracy-memory` helper built by `build tracy`.
  The plot samples live bytes at dispatch message timestamps; the peak
  includes changes between samples. These pools can omit scratch, circular
  buffers and other hardware reservations. Missing L1 data is unavailable.
- **Checks:** inspect per-step numerical comparisons and the worker log,
  including partially completed runs.

### Chip, NoC traffic and data sources

For a new capture, first prepare TT-Sim, Tracy and the TT-XLA environment
as described below. `--noc` instruments kernels and adds profiling overhead.

`--capture-mode minimal` records operations without device profiling (the
ordinary CLI default, also `--no-noc`). `benchmark` enables device kernel
timing, mid-run dumps and the existing memory trace. `full` adds detailed
NoC traffic (`--noc`, the desktop default). In presets and `ProfileRequest`,
set `device_timing=True` and `noc=False` for benchmark mode. Older `noc=True`
profiles implicitly enable timing. See [screens and confirmations](profile-capture.md#screen-and-confirm-inference-variants).

```bash
uv run tt-profile run tiny_cnn --backend ttsim --backward matmul --noc
# Alternatively use the locally compiled TT-XLA stack in Podman:
bash scripts/stack.sh run tiny_cnn --backend ttsim --backward matmul --noc
uv run tt-explorer-ui --view chip
# Pin the NoC 1 northbound link at physical (0,10) for a recorded run:
uv run tt-explorer-ui RUN_ID --link 1:0,10:0,9
# Compare modeled demand against an assumed 32 bytes per tick per link:
uv run tt-explorer-ui RUN_ID --view chip --link-capacity 32
```

**Chip / NoC** uses the saved SoC descriptor and matches device and dispatch
IDs in `traces/noc/noc_trace*.json`. The physical grid shows Tensix tiles,
DRAM endpoints grouped by channel, Ethernet, PCIe, ARC and routers. For an
older run the viewer can show the local reference topology; rerun with
`--noc` to capture actual transfers.

- Teal tiles indicate Tensix cores with recorded activity. Inactive cores
  stay grey. DRAM endpoints are amber, Ethernet blue, PCIe violet and ARC rose.
- Scroll over the chip to zoom around the pointer from 100% to 800%.
  Middle-drag to pan. Use **+** or **−** to zoom from the centre, and **F**,
  the fit button or a double-click on the background to fit the chip.
- **Physical routes** follows modeled traffic through individual routers.
  Cyan and purple identify NoC 0 and NoC 1. Orange marks links used by
  multiple distinct flows within a dispatch.
- **Shared routes** isolates those shared links. Hover one to trace the
  complete route of its largest flow.
- **Direct connections** draws arrows from sources to receivers, skipping
  intermediate routers. Hover a tile to reveal connections on dense maps.
- All views include reads and writes. The flow summary identifies the
  transfer type, and the pinned-link chart includes both.
- **Arrows** controls width: **Data volume** (default), **Transport cost**
  or **Link pressure**. **Heat** shows **Link pressure** (default),
  **Shared flows**, **DRAM traffic**, **Transport cost** or **Off**.
  Without timing, pressure heat temporarily switches to **Shared flows**.
  Pressure assumes 60.9 B/tick per directed link unless overridden. See the
  [metric guide](profile-analysis.md#chip--noc-arrows-and-heat) for units and calculations.
- Heat spreads from hops, each source's highest outgoing pair in **Direct connections**,
  or DRAM tiles. Hover to see original values.
  Uncheck **Show arrows** for heat alone, or choose **Heat → Off** for arrows alone.
- To compare the networks, select **Both NoCs**, **Heat → Link pressure**,
  then **⚙ → Heat mode → Dual NoC**. Cyan shows NoC 0, purple shows NoC 1
  and white shows high demand on both. The two gauges below the map show
  each network's peak link pressure. Hover a router to compare outgoing
  pressure, rate, flow count and distance.
- **NoC imbalance** highlights the difference at each router. Cyan means
  NoC 0 is higher, purple means NoC 1 is higher and dark means similar
  demand. Each pane remembers its mode. **Combined** is the default and
  applies temporarily with a single NoC or heat turned off. Scales use peaks
  across complete dispatches matching the operation filters. In both comparison
  modes, pressure heat uses 100% capacity.
- Hover a tile for incoming and outgoing paths. Hover a lane or endpoint
  curve to follow its largest flow from the coloured source circle to the
  arrowhead at each outlined receiver. Pulses show direction and split at
  multicast branches. The summary shows payload endpoints, bytes, modeled
  hops, NoC and direction. Dense maps show full markers on inspection.
- Click a lane, endpoint curve or ranked inspector link to **pin** it.
  Choose a flow in the inspector or **Show all flows**. The slider steps
  through the selected commands. The link chart tracks all users of the
  pinned hop across dispatches. Click a dispatch to jump to it.
  Click a tile centre to inspect the core, or a **Data sources** link to
  isolate a sender. **Source only** appears by the transfer slider when a
  tile is selected. **Reset** or **Esc** clears the selection.
- Arrows follow payloads: a read returns data **from** the remote endpoint
  to the issuing core. A write sends data from the issuer. The
  [Blackhole routing model](https://github.com/tenstorrent/tt-isa-documentation/blob/main/BlackholeA0/NoC/RoutingPaths.md)
  goes east then south on NoC 0 and north then west on NoC 1. Two edge
  stubs represent one wraparound hop. A crossing at a tile does not share
  a link. Repeated commands with identical endpoints count as one flow.
  Multicast uses the union of routes to receivers, counting common hops
  once per command; its broadcast-axis flag is absent from the trace.
  Link loads exclude headers, read requests, acknowledgements and unknown
  endpoints. Sharing is a routing estimate and does not prove a stall or
  simultaneous use. `reports/noc.json` includes `modeled_links` per dispatch.
  The physical source does not by itself identify a weight or activation.
- The inspector and `reports/noc.json` show injected payload bytes divided
  by the span from the earliest recorded BRISC/NCRISC kernel start to the
  last end for that dispatch. Multicast counts once at the source. Filtering
  changes the numerator only. Missing or inconsistent markers leave the
  rate unavailable. **NoCs · payload rate** stacks NoC 0 (cyan, bottom)
  and NoC 1 (purple, top) for each dispatch. Hover a bar for its breakdown.
  The chip's fabric filter affects the map; the chart retains both networks
  in the payload-rate chart. Pinning a link adds its rate alongside a
  multi-metric selection or replaces a single chart.
- **B/tick** describes simulator activity. Animation illustrates direction;
  its speed has no timing significance. A positive reported clock or
  `tt-explorer-ui --clock-mhz N` adds a clock-scaled estimate (`B/tick × MHz / 1000`
  in decimal GB/s). Measure silicon separately for real bandwidth.

## Get the source

From the workspace root, with Python 3.9+ and Git 2.43+:

```bash
python3 scripts/bootstrap.py
python3 scripts/bootstrap.py --check
```

The first command creates the workspace directories, fetches shallow checkouts
from [revisions.lock](../revisions.lock), applies the [local patches](../patches/)
and initialises recursive submodules. It can be rerun after an interrupted
download. `--check` verifies origins, base revisions, patched trees, tracked
changes and submodule revisions offline without changing the checkouts.

| Checkout under `output/upstream/` | Role |
| --- | --- |
| `pytorch/` | CPU reference, FX, AOTAutograd |
| `pytorch/xla/` | Tenstorrent's PyTorch/XLA fork, checked out inside PyTorch |
| `tt-xla/` | `torch.compile` backend and PJRT plugin |
| `tt-mlir/` | Compiler, runtime callbacks and TTRT tools |
| `tt-metal/` | TT-NN, TT-Train, low-level kernels, Tracy and UMD |
| `ttsim/` | Blackhole simulator |
| `sfpi/` | Device compiler toolchain |
| `tt-lang/` | Kernel generation |

`output/upstream/` and `output/toolchains/` are local to each machine. Keep
upstream revisions in the lock and Workbench changes in [patches/](../patches/).

### Local compiler and training fixes

Bootstrap applies `patches/fixes/<repo>/NN-description.patch` in number order
and checks out a reproducible local commit with a detached HEAD. It skips
`patches/candidates/` and `patches/performance/`. Both are opt-in. An existing
branch based on the pin with the same patched tree is left in place. Rerun
bootstrap after changing a patch. If a checkout has local edits or divergent
commits, save your work and return to the locked revision first.

The [fix guide](../patches/fixes/README.md) lists each fix and explains how the
BatchNorm running-variance correction works with TT-XLA's prebuilt PyTorch/XLA
wheel. The next TT-Sim capture rebuilds the stack when its inputs change.

```bash
uv run tt-profile suite --name default --description default \
  --models tiny_cnn tiny_mlp alexnet resnet18 residual_cnn encoder_decoder_cnn simple_transformer vit \
  --backend ttsim --precision bfloat16 --backward native --steps 2 --seed 7 --noc --workers 4
```

Models can still exceed the BF16 gradient tolerances when CPU and
TT-Sim round near-zero activations to opposite sides of a ReLU threshold.

## Experiment outputs

Keep application code in `projects/`, model implementations in `models/`
and benchmark configurations in `benchmarks/`.
Each individual run gets a fresh `output/runs/single/<run-id>/` directory so its inputs,
traces and reports stay together. For example:

```text
output/runs/single/2026-12-25_06-56-55Z_tiny-cnn-cpu_5de67cbb/
├── manifest.json    # Source revisions, configuration and seed
├── inputs/          # Initial weights, inputs and output gradient
├── graphs/          # FX, StableHLO, TTIR and TT-NN
├── traces/          # Raw execution records
├── tensors/         # Outputs and gradients
├── reports/         # Summaries and attribution tables
├── generated/       # TT-Metal inspector and kernel inventory, when available
└── logs/
```

Start at `reports/summary.md` for execution status, numerical results, coverage
and links to the full reports. `comparison.json` contains per-tensor checks and
`traces/phases.jsonl` records synchronized host times by step and pass.
Each invocation has one entry in `events.json`.
`associations.json` links an event to zero or more graph nodes and their
original FX IDs. `runtime.json` preserves TT runtime locations; `lowering.json`
indexes IR operations, files, line numbers and surviving node markers.
`groups.json` counts events by step, phase and module set. Device events
carry actual dispatch IDs, program hashes, reported cache flags and kernel
information where available. `kernels.json` groups compute and data-movement
kernel sources by compiled name and lists their dispatches. The unmodified
raw capture stays in `traces/` until [archiving](profile-capture.md#archive-saved-runs).
An archived manifest records `archive.version`, creation time, cleanup state,
disk usage and the SHA-256 of `reports/measurements.zip`. This ZIP holds
device timing spans, clock frequency, compressed NoC records and the worker
log when available. Explorer reads it without extracting files.

Version 2 manifests use `warmup_steps`, `measured_steps` and `total_steps`.
For version 1, `steps` included warm-up. Use `tt_trace.artifacts.step_counts`
for both formats. New run settings are stored directly in the manifest. Use
`tt_trace.artifacts.saved_profile` to extract a reusable preset.
If setup fails before execution, `stage: "setup"` marks a diagnostic run.
Check `logs/setup.log` and any build or fixture logs. The profiler skips
subsequent stages and leaves unavailable measurements empty.

## Blackhole simulator and TT-XLA

The following setup uses `--stack reference`. For the opt-in isolated
`--stack aligned` build, shared compiler revisions with TT-Crank, compatibility
checks and matched ResNet-18 campaigns, see [compiler alignment](stack-alignment.md).

After [fetching the upstream sources](#get-the-source), use a C++20 compiler, CMake, Ninja,
pkg-config, Git, FreeType development headers and rootless Podman. Allow substantial disk
space for the [Ubuntu source build](#ubuntu-2404-source-build). From clean checkouts:

```bash
uv run tt-profile build simulator
uv run tt-profile build tracy
uv run tt-profile smoke
```

The simulator build checks the PCI ID (`1e52:b140`) and stages `libttsim.so`
beside `soc_descriptor.yaml`. `smoke` runs a synchronised 32×32 addition on
TT-Sim and verifies every element. The runner sets the simulator path, slow
dispatch and SFPLOADMACRO setting for its child process. For other programs,
`source scripts/blackhole-env.sh` sets those variables in the current Bash shell.

Profiling and smoke tests use the current Git checkouts. The first run enters
the nested incremental builds and records their inputs and binary hashes in
`output/build/profile-stack.json`. A change invalidates the cached build. Within
a suite this setup runs once. The worker checks loaded libraries against the
recorded hashes. See [suite capture](profile-capture.md#profile-a-suite).

TT-Sim captures use the local source build in Podman. Remove `tt_python` from
old presets before reusing them. Historical captures remain readable.
See `build.json` and `logs/libraries.json` for the actual build.

```bash
uv run tt-profile run tiny_cnn --backend ttsim --reference CPU_RUN_ID --tt-mode default
uv run tt-profile run tiny_cnn --backend ttsim --reference CPU_RUN_ID --tt-mode metadata
uv run tt-profile run tiny_cnn --backend ttsim --reference CPU_RUN_ID --backward matmul
TEST_TTSIM=1 uv run pytest -q
```

`--tt-mode default` keeps TT-XLA's default executor. `metadata` (the profiler
default) uses TT-XLA's legacy metadata interpreter to carry node IDs into
StableHLO, TTIR, TT-NN and Tracy. The reader pairs dispatch messages with
the preceding MLIR operation location within explicit synchronised phase
boundaries. It checks the five-field device message format and cross-checks
full records against their JSON identifiers. Missing or contradictory evidence
stays unresolved. Compiler-added argument markers are counted separately.
The trace cannot recover input contributors lost during fusion. Simulator
host times include compilation and instrumentation; hardware performance,
device durations and counters require silicon.

### Backward path and numerical gates

`--backward native` is the baseline. Earlier TT-XLA builds with native 1×1 backward
hit `Reader indices buffer page size 132 exceeds worst-case CB size 64` at
8×8, 16×16 and 32×32. The forward tensors, exported programs and failure
logs are kept. `--backward matmul` explicitly decomposes only the gradient
of these batch-one, ungrouped, bias-free 1×1 convolutions into `Wᵀ @ dy`
and `dy @ xᵀ` with spatial dimensions flattened. The model and forward
convolutions stay unchanged. This variant can complete both steps even where
the native path fails.

| Input precision | Absolute tolerance | Relative tolerance | Relative L2 limit |
|---|---:|---:|---:|
| `float32` (CPU default) | 1e-5 | 1e-5 | 1e-5 |
| `bfloat16` (TT default) | 0.125 | 0.05 | 0.04 |

All tensors must match shape, be finite and pass both `allclose` and relative
L2 checks. `--atol`, `--rtol` and `--relative-l2` set limits **before** a run.
The two-layer BF16 matmul variant at seed 7 exceeded the input and first-layer
gradient limits on the pinned source build. `--fp32-acc` requests FP32 destination registers;
the [matrix engine](https://github.com/tenstorrent/tt-metal/blob/d04395ed862b4c65eb6877000c40200f456cb74e/docs/source/tt-metalium/tt_metal/advanced_topics/fp32_accuracy.rst)
can still use reduced precision. `run` exits 1 for execution or missing-trace
failures and 2 for numerical mismatches; `compare` exits 2 on mismatches.
Worker execution has no default deadline. `--timeout SECONDS` limits startup,
compilation and all steps. `--no-timeout` clears a preset limit.

## Ubuntu 24.04 source build

`scripts/stack.sh` uses rootless Podman and calculates the TT-XLA Ubuntu
24.04 CI image tag from the locked repositories. It mounts this workspace,
expands TT-MLIR history for version detection, and
builds TT-Metal, TT-MLIR and TT-XLA with profiling and runtime debug enabled.
For builds made before the move to `output/`, Podman also mounts the source
and toolchain directories at their former paths inside the container.
Allow substantial disk space and build time. Native builds default to 16 parallel
jobs for TT-Sim, Tracy and the compiler stack, including automatic builds during
capture. Set `JOBS` to override the limit, for example `JOBS=8` on a machine with
less RAM. Suite concurrency is controlled separately by `--workers`.

```bash
uv run tt-profile build stack
bash scripts/stack.sh run tiny_cnn --backend ttsim --backward matmul
```

By default the build uses the matching LLVM/MLIR toolchain in the CI image.
For a locally compiled toolchain, run `uv run tt-profile build llvm`
first and set `LOCAL_LLVM=1` for both the stack build and subsequent commands
in a fresh build tree. The toolchain build downloads LLVM, StableHLO, Shardy
and FlatBuffers and applies TT-MLIR's pinned patches.
TT-XLA's default environment still downloads wheels for PyTorch, PyTorch/XLA
and TT-Lang; TT-Metal normally downloads SFPI. Rebuilding these dependencies
from the corresponding sources is a separate step. The lock covers the eight
source checkouts. The initial build still requires network access.

When changing pins, follow `tt-xla/third_party/CMakeLists.txt` to TT-MLIR,
then `tt-mlir/third_party/CMakeLists.txt` to TT-Metal. Its `tt_metal/` directory
pins `ttsim-version` and `sfpi-version`. PyTorch/XLA and TT-Lang were matched
to the source revisions embedded in TT-XLA's required wheels. Keep TT-Lang's
own TT-Metal submodule at its recorded revision (`c04ae275`); the TT-XLA
runtime uses `d04395ed`. TT-XLA's `scripts/build_torch_xla.sh` defaults to
pulling a moving branch into a separate directory, so running it unchanged
would bypass the workspace pins.
