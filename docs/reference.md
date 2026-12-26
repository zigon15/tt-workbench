# TT Workbench reference

For a first capture, see [Projects](../projects/README.md). Run all commands
below from the repository root.

- [Workspace](#workspace) and [run files](#experiment-outputs)
- [Profiler](#run-the-profiler) and [Trace Explorer](#trace-explorer)
- [Upstream sources](#get-the-source), [Blackhole simulator](#blackhole-simulator-and-binary-tt-xla)
  and [Ubuntu source build](#ubuntu-2404-source-build)

## Workspace

Each project and package has its own `pyproject.toml` and uses `uv_build`.
The [uv workspace](../pyproject.toml) shares one `uv.lock` and one set of
[upstream revisions](../revisions.lock).

| Member | Purpose |
|---|---|
| [Profiler](../projects/profiler/) | `tt-profile` captures training and inference, compares tensors and rebuilds reports. |
| [Trace Explorer](../projects/trace-explorer/) | `tt-explorer-ui` opens and compares saved runs in PySide6 and can launch the profiler in a separate process. |
| [tt-trace](../packages/tt-trace/) | Run files, source attribution, IR indexing, Tracy and NoC readers. |
| [tt-topology](../packages/tt-topology/) | Physical tile coordinates, DRAM endpoints and directional routing. |
| [tt-memory](../packages/tt-memory/) | Logical and padded tensor sizes, buffer lifetimes and peak usage. |
| [Experiments](../experiments/) | Reproducible model fixtures shared by the backends. |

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
uv run tt-profile                         # Questionary menu in a terminal
uv run tt-profile run -i                  # prompt for missing selections
uv run tt-profile run single_conv --backend cpu
uv run tt-profile run tiny_cnn --backend cpu --seed 7 --steps 2 --size 8
uv run tt-explorer-ui                     # open the latest run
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

For training, the eager FP32 reference uses a seeded input, initial weights and a fixed random
output gradient. There is no optimiser update. Each step clears gradients and
uses the same fixture. The CPU worker runs the AOTAutograd graphs through an
FX interpreter and records actual node calls. `compare` checks that the
experiment, step count and input fingerprint match. `replay` rebuilds the
report from saved data and requires no accelerator or XLA installation.

### Compiler settings

`tt-profile options` prints the model registry, defaults, allowed values and
detected compiler controls as JSON. `--tt-python PATH` probes another installation.
Detection checks for backend and PJRT option keys. A graph or runtime can still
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
| `--optimization-level 0/1/2` | Select baseline, optimizer with convolution fusion, or additional memory layout optimization. |
| `--const-eval`, `--const-eval-cpu` | Evaluate constant subgraphs ahead of time and choose whether to run them on CPU. Omit CPU placement when constant evaluation is off. |
| `--permute-matmul-fusion`, `--dram-saving` | Experimental transpose fusion and DRAM memory management. |
| `--math-fidelity` | `lofi`, `hifi2`, `hifi3`, `hifi4` or `ttnn_default` (let each operation choose). Check accuracy after changing this. |
| `--fp32-acc` | Request FP32 destination accumulation; `--no-fp32-acc` explicitly disables it. |
| `--profiler-program-support-count N` | Override the device profiler program buffer count with `--noc`. |

### ResNet-18 inference

`resnet18` uses seeded random weights, one RGB image and a 1,000-class
classifier. It runs in evaluation mode without gradients. `--size` accepts
32 (default), 64 or 224. The smaller images keep the same stem and eight
residual blocks, but change the spatial workload and core participation.
Use `--forward-only` to run the other CNNs in inference mode too.

```bash
uv run tt-profile run resnet18 --backend cpu --size 32 --steps 1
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
TT-Sim can still return partial markers, especially on the last classifier
dispatch. Treat those core counts as lower bounds. Use **Steps** to inspect
operations that lack complete cycle timing.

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

Use **Visualize** from the Questionary menu or launch the viewer on the host.
The full workspace also supports `tt-profile visualize` for existing scripts.

```bash
uv run tt-profile visualize -i
uv run tt-explorer-ui RUN_ID --step 1 --phase backward --module conv1
uv run tt-explorer-ui /path/to/run --view chip
```

![A PyTorch convolution traced through TT-XLA, compiler IR and device kernels](images/operation-path.png)

The viewer reads the saved JSON, CSV and source files without executing a
model. Choose a run from the header, or open a run folder with **Ctrl+O**.
The header keeps stepping, step/pass/layer filters and search together,
wrapping to a second row when space is tight. Use **Left/Right** to step through operations,
**Home/End** to jump, and **Ctrl+F** to find a kernel, layer or dispatch ID.
Runs with NoC data open with **NoCs · payload rate**, **Compute · MOp** and
**Data transfer · bytes**. Other runs open with **Compute · MOp**.
Use the chart dropdown to check one or more metrics. Each chart has its own
vertical scale. Click or drag across any chart to select the same operation
in all of them. Scroll the timeline panel to reach additional charts.
The [Performance box](profile-analysis.md#timeline-performance-box) on the
right stays in place and summarizes all matching calls. Hover over a metric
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
follow the last chip pane you used. Click **?** beside a control for a short
explanation. Drag dividers to resize panes. The viewer remembers layout and
pane settings between sessions. A wide window with a
chip capture starts with **Op path** and **Chip / NoC** side by side on first
use. `--view` opens the requested view on its own.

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
`--screenshot FILE` also works with `tt-profile visualize` and exits after rendering.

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

Choose **Layer** for one layer, step and pass, **Model** for all filtered
operations, or **Operation** for one call. Each pane offers three views:

- **Layered graph** connects runtime calls to device dispatches and kernels.
  Select a block to highlight its related calls. Dashed connections indicate
  shared source markers across compiler stages. The filter button toggles rows.
- **Flame graph** groups calls by layer. Width represents dispatch count.
  Kernel slots split the parent width equally (C = compute, D = data movement).
- **Execution timeline** aligns layers, runtime operations, dispatches and
  kernels in recorded order. Each column represents one event, independent of
  duration. The numbers match the operations list.

Drag to pan and use Ctrl+wheel to zoom. Double-click a stage for its source,
or click a kernel to open its C++ file. Local TT-Metal sources may differ
from a wheel.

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

```bash
uv run tt-profile run tiny_cnn --backend ttsim --backward matmul --noc
# Alternatively use the locally compiled TT-XLA stack in Podman:
bash scripts/stack.sh run tiny_cnn --backend ttsim --backward matmul --noc
uv run tt-explorer-ui --view chip
# Pin the NoC 1 northbound link at physical (0,10) for a recorded run:
uv run tt-explorer-ui RUN_ID --link 1:0,10:0,9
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
- **Link load** draws directed router hops. Width scales with payload volume
  in the current selection. Cyan and purple identify NoC 0 and NoC 1;
  **orange** marks hops used by multiple distinct source/destination flows
  within a dispatch. **Shared links** isolates those hops. **Endpoints**
  keeps the direct connections and dense core I/O heat map available.
- Hover a hop for its users and rate. Click the arrow or a ranked link in the
  inspector to **pin** it. The map shows the contributing paths, the slider
  steps through those commands and the lower chart follows that link across
  dispatches. Click a flow to see its first command or a dispatch to jump to it.
  Click a tile centre to inspect the core, or a **Data sources** link to
  isolate a sender. **Reset** or **Esc** clears the selection.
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
from [revisions.lock](../revisions.lock) and initialises recursive submodules.
It can be rerun after an interrupted download. `--check` verifies the origins,
commits, tracked changes and submodule revisions offline. Both commands stop
on a checkout that has diverged. Save local edits or switch back to the
locked commit before bootstrapping again. Untracked files are ignored.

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

`output/upstream/` and `output/toolchains/` are local to each machine. To record changes to
upstream code, commit them in the relevant checkout and make the new commits
available before updating the lock.

## Experiment outputs

Keep application code in `projects/` and version-controlled experiment definitions
and fixtures in `experiments/`.
Each run gets a fresh `output/runs/<experiment>/<run-id>/` directory so its inputs,
traces and reports stay together. For example:

```text
output/runs/tiny_cnn/20261225T065655Z_cpu_5de67cbb/
├── manifest.json    # Source revisions, configuration and seed
├── inputs/          # Initial weights, inputs and output gradient
├── graphs/          # FX, StableHLO, TTIR and TT-NN
├── traces/          # Raw execution records
├── tensors/         # Outputs and gradients
├── reports/         # Summaries and attribution tables
├── generated/       # TT-Metal inspector and kernel inventory, when available
└── logs/
```

Start at `reports/summary.md`. Each invocation has one entry in `events.json`.
`associations.json` links an event to zero or more graph nodes and their
original FX IDs. `runtime.json` preserves TT runtime locations; `lowering.json`
indexes IR operations, files, line numbers and surviving node markers.
`groups.json` counts events by step, phase and module set. Device events
carry actual dispatch IDs, program hashes, reported cache flags and kernel
information where available. `kernels.json` groups compute and data-movement
kernel sources by compiled name and lists their dispatches. The unmodified
raw capture stays in `traces/`.

## Blackhole simulator and binary TT-XLA

After [fetching the upstream sources](#get-the-source), use a C++20 compiler, CMake, Ninja,
pkg-config, Git and the FreeType development headers. The following prepares
a separate TT environment without installing system packages:

```bash
uv run tt-profile build simulator
uv run tt-profile build tracy
uv run tt-profile build wheel
uv run tt-profile smoke
```

The simulator build checks the PCI ID (`1e52:b140`) and stages `libttsim.so`
beside `soc_descriptor.yaml`. `smoke` runs a synchronised 32×32 addition on
TT-Sim and verifies every element. The runner sets the simulator path, slow
dispatch and SFPLOADMACRO setting for its child process. For other programs,
`source scripts/blackhole-env.sh` sets those variables in the current Bash shell.

The wheel in `output/toolchains/tt-venv/` is an **alternative runtime** to the source
build. Its TT-XLA/TT-MLIR/TT-Metal commits are `873c53c4`, `e2b21a72`,
`d5f9bc4a`, with SFPI 7.69.0. See `manifest.json` for the installed plugin
build and `inputs/revisions.lock` for the separate source pins. The CLI uses
the active interpreter when it contains PJRT, otherwise the wheel environment.
`--tt-python /path/to/venv/bin/python` selects a specific interpreter.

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

`--backward native` is the baseline. On the above wheel, native 1×1 backward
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
gradient limits on both the wheel and the pinned source build. `--fp32-acc` requests FP32 destination registers;
the [matrix engine](https://github.com/tenstorrent/tt-metal/blob/d04395ed862b4c65eb6877000c40200f456cb74e/docs/source/tt-metalium/tt_metal/advanced_topics/fp32_accuracy.rst)
can still use reduced precision. `run` exits 1 for execution or missing-trace
failures and 2 for numerical mismatches; `compare` exits 2 on mismatches.
Use `--timeout` to override the default 600-second worker limit.

## Ubuntu 24.04 source build

`scripts/stack.sh` uses rootless Podman and calculates the TT-XLA Ubuntu
24.04 CI image tag from the locked repositories. It mounts this workspace,
expands TT-MLIR history for version detection, and
builds TT-Metal, TT-MLIR and TT-XLA with profiling and runtime debug enabled.
For builds made before the move to `output/`, Podman also mounts the source
and toolchain directories at their former paths inside the container.
Allow substantial disk space and build time. Adjust `JOBS` for available RAM.

```bash
JOBS=4 uv run tt-profile build stack
bash scripts/stack.sh run tiny_cnn --backend ttsim --backward matmul
```

By default the build uses the matching LLVM/MLIR toolchain in the CI image.
For a locally compiled toolchain, run `JOBS=4 uv run tt-profile build llvm`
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
