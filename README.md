# TT Workbench

An independent collection of tools and experiments for Tenstorrent hardware.
Capture a PyTorch training step, follow a layer through the compiler to its
device kernels, and inspect which transfers share a network-on-chip link.
Start on a CPU or simulate Blackhole without a physical card.

![Trace Explorer showing routed NoC traffic for a TinyCNN matmul](docs/images/blackhole-noc.png)

## Workspace

Each project and package has its own `pyproject.toml`. The [uv workspace](pyproject.toml)
shares one `uv.lock` and one set of [upstream revisions](revisions.lock).

| Member | Purpose |
|---|---|
| [Training profiler](projects/profiler/) | `tt-profile` captures training passes, compares tensors and rebuilds reports. |
| [Trace Explorer](projects/trace-explorer/) | `tt-explorer-ui` opens saved runs in PySide6 without importing PyTorch. |
| [tt-trace](packages/tt-trace/) | Run files, source attribution, IR indexing, Tracy and NoC readers. |
| [tt-topology](packages/tt-topology/) | Physical tile coordinates, DRAM endpoints and directional routing. |
| [tt-memory](packages/tt-memory/) | Logical and padded tensor sizes, buffer lifetimes and peak usage. |
| [Experiments](experiments/) | Reproducible model fixtures shared by the backends. |

The [profiler roadmap](docs/roadmaps/tenstorrent-profiler-roadmap.md) starts with
two identical-shaped convolutions. A future placement project can use
`tt_topology.payload_route` to score candidate core assignments and `tt_memory`
to check their memory requirements. Placement optimisation is still planned.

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
`replay`. Supply `--output DIR` to change the run store.

```bash
uv run tt-profile run --help
uv run tt-profile compare CPU_RUN_ID CANDIDATE_RUN_ID
uv run tt-profile replay RUN_ID
uv run pytest -q
```

The eager FP32 reference uses a seeded input, initial weights and a fixed random
output gradient. There is no optimiser update. Each step clears gradients and
uses the same fixture. The CPU worker runs the AOTAutograd graphs through an
FX interpreter and records actual node calls. `compare` checks that the
experiment, step count and input fingerprint match. `replay` rebuilds the
report from saved data and requires no accelerator or XLA installation.

### Run one project independently

From the repository root, use `--package` to select just one member. For
example, the first command installs no PyTorch dependencies and the second
requires no Qt libraries.

```bash
uv run --locked --isolated --no-dev --package tt-trace-explorer tt-explorer-ui /path/to/run
uv run --locked --isolated --no-dev --package tt-profiler tt-profile run tiny_cnn
```

`uv build --all-packages` builds distributions for all members. The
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

![A PyTorch convolution traced through TT-XLA, compiler IR and device kernels](docs/images/operation-path.png)

The viewer reads the saved JSON, CSV and source files without executing a
model. Choose a run from the header, or open a run folder with **Ctrl+O**.
Use **Left/Right** to step through operations, **Space** to play or pause,
**Home/End** to jump, and **Ctrl+F** to find a kernel, layer or dispatch ID.
Drag across the lower chart to scrub. The horizontal axis is execution order.

To build the standalone Linux viewer from this workspace, run:

```bash
uv run tt-profile build viewer
./dist/trace-explorer
./dist/trace-explorer RUN_ID --view chip --screenshot noc.png
```

The executable includes PySide6 and the offline readers. It opens saved runs
without a Python environment, PyTorch or a simulator. It looks for `output/`
and optional TT-Metal kernel sources relative to the launch directory.
Pass a run directory or `--output DIR` to browse captures elsewhere.
`--screenshot FILE` also works with `tt-profile visualize` and exits after rendering.

Controls and backgrounds stay graphite. Teal and purple mark forward and
backward work, and blue traces memory. In **Op path**, coloured labels and
edge stripes distinguish the PyTorch frontend, compiler stages and kernels.

- **Op path:** follow captured PyTorch, FX, AOTAutograd, TT-XLA, StableHLO,
  TTIR, TT-NN, dispatch and kernel records. Select a card to open the matching
  source, graph or IR sites. The source selector also steps through compute
  and data-movement kernels. Local TT-Metal sources may differ from a wheel.
  Playback steps through recorded events; it does not single-step RISC-V instructions.
- **Data flow:** select an FX, AOT or MLIR graph. The arrows use recorded inputs
  or local SSA operands. Scroll to pan, Ctrl+wheel to zoom, and select a node
  to inspect its source. Missing provenance stays unresolved.
- **Memory:** compare logical and padded tensor sizes, including input and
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
  rate unavailable. The timeline can show both NoCs, either fabric, or memory.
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
from [revisions.lock](revisions.lock) and initialises recursive submodules.
It can be rerun after an interrupted download. `--check` verifies the origins,
commits, tracked changes and submodule revisions offline. Both commands stop
on a checkout that has diverged. Save local edits or switch back to the
locked commit before bootstrapping again. Untracked files are ignored.

| Checkout under `upstream/` | Role |
| --- | --- |
| `pytorch/` | CPU reference, FX, AOTAutograd |
| `pytorch/xla/` | Tenstorrent's PyTorch/XLA fork, checked out inside PyTorch |
| `tt-xla/` | `torch.compile` backend and PJRT plugin |
| `tt-mlir/` | Compiler, runtime callbacks and TTRT tools |
| `tt-metal/` | TT-NN, TT-Train, low-level kernels, Tracy and UMD |
| `ttsim/` | Blackhole simulator |
| `sfpi/` | Device compiler toolchain |
| `tt-lang/` | Kernel generation |

`upstream/` and `toolchains/` are local to each machine. To record changes to
upstream code, commit them in the relevant checkout and make the new commits
available before updating the lock.

## Experiment outputs

Keep application code in `projects/` and version-controlled experiment definitions
and fixtures in `experiments/`. Bootstrap creates `output/`, which Git ignores.
Give each run a fresh `output/<experiment>/<run-id>/` directory so its inputs,
traces and reports stay together. For example:

```text
output/tiny_cnn/20261225T065655Z_cpu_5de67cbb/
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

After bootstrapping the repositories, use a C++20 compiler, CMake, Ninja,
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

The wheel in `toolchains/tt-venv/` is an **alternative runtime** to the source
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
24.04 CI image tag from the locked repositories. It mounts this workspace at
the same absolute path, expands TT-MLIR history for version detection, and
builds TT-Metal, TT-MLIR and TT-XLA with profiling and runtime debug enabled.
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
