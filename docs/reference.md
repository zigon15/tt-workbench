# TT Workbench reference

[Quick start](../README.md#quick-start) · [Capture](profile-capture.md) ·
[Compiler settings](#compiler-settings) · [Trace Explorer](#trace-explorer) ·
[Run files](#experiment-outputs) · [Python API](#python-api)

## Workspace

Run commands from the repository root. The Python 3.12 workspace shares
[uv.lock](../uv.lock) and the TT stack uses [revisions.lock](../revisions.lock).

| Directory | Contents |
|---|---|
| [projects/](../projects/README.md) | Profiler and Trace Explorer applications |
| [packages/](../packages/) | `tt-trace` for attribution, measurements and archives; `tt-topology` for routing; `tt-memory` for tensor sizes and allocation lifetimes |
| [models/](../models/README.md) | PyTorch implementations and capture policies |
| [benchmarks/](../benchmarks/README.md) | Campaigns and reusable suite presets |
| [patches/](../patches/README.md) | Standard fixes and optional compiler changes |

### Local files

Git ignores `.venv/` and `output/`. Under `output/`, `upstream/` holds
source checkouts, `toolchains/` holds installed tools and the container home,
and `runs/` holds captures. `downloads/`, `build/`, `dist/`, `logs/` and
`cache/` hold downloads, build intermediates, distributions, logs and caches.
**Keep `output/` intact** when cleaning builds: it may contain local changes,
saved runs and large patched stacks. Review [run retention](profile-capture.md#archive-saved-runs)
before reclaiming space.

Run `uv run pytest -q` for local regression tests. Set `TEST_TTSIM=1` only
when intentionally running simulator tests on a configured stack.

## Get the source

For TT-Sim, use Python 3.9+ and Git 2.43+ to fetch the pinned repositories
and recursive submodules, then verify them offline:

```bash
python3 scripts/bootstrap.py
python3 scripts/bootstrap.py --check
```

Bootstrap can resume interrupted downloads. `--check` verifies origins, pins,
patched trees, tracked changes and submodules without modifying checkouts.

### Local compiler and training fixes

Bootstrap applies [standard fixes](../patches/fixes/README.md) in order and
creates a reproducible detached commit. A branch based on the pin with the
same tree can stay in place. Save any divergent work before returning to the
pin. Rerun bootstrap after changing a standard fix. Use the
[suite runner](profile-capture.md#test-optional-patches) for optional sets.

## Blackhole simulator and TT-XLA

After [workspace setup](../README.md#quick-start) and [bootstrap](#get-the-source),
install a C++20 compiler, CMake, Ninja, pkg-config, FreeType development headers
and rootless Podman. Allow substantial time and disk space for the first
[source build](#ubuntu-2404-source-build).

```bash
uv run tt-profile build simulator
uv run tt-profile build tracy
uv run tt-profile smoke
```

The simulator build verifies PCI ID `1e52:b140` and stages `libttsim.so`
beside `soc_descriptor.yaml`. `smoke` checks a synchronised 32×32 addition
element by element. The runner configures simulator paths, slow dispatch
and SFPLOADMACRO in its child process. For other programs, use
`source scripts/blackhole-env.sh` in Bash. Unset `TT_METAL_RUNTIME_ROOT`
and `TT_PJRT_PLUGIN_DIR` for managed captures.

Smoke tests and profiles refresh the stack when build inputs change.
`output/build/profile-stack.json` records inputs and binary hashes. Workers
verify loaded libraries; see `build.json` and `logs/libraries.json` in the
capture. Setup runs once per suite.

`--tt-mode metadata` (default) uses TT-XLA's legacy interpreter to carry node
IDs through StableHLO, TTIR, TT-NN and Tracy. `--tt-mode default` uses the
ordinary TT-XLA executor. Fusion can lose source markers; missing or conflicting
attribution stays unresolved. Measure physical hardware separately.

### Ubuntu 24.04 source build

`scripts/stack.sh` selects the TT-XLA CI image from the pins, mounts the
workspace and builds TT-Metal, TT-MLIR and TT-XLA with profiling and runtime
debug enabled. Native builds default to 16 jobs. Set `JOBS=8` when running
`uv run tt-profile build stack` to reduce build concurrency independently
of capture workers.

The image supplies LLVM/MLIR. For a local toolchain, start with a fresh build
tree, run `uv run tt-profile build llvm` and set `LOCAL_LLVM=1` for the stack
build and subsequent commands. Initial builds require network access for
dependencies, including PyTorch, PyTorch/XLA and TT-Lang wheels and SFPI.

When updating pins, follow `third_party/CMakeLists.txt` from TT-XLA to TT-MLIR
to TT-Metal, then `tt_metal/{ttsim,sfpi}-version`. Match PyTorch/XLA and
TT-Lang to the wheel revisions. Keep TT-Lang's own TT-Metal submodule pinned
independently. TT-XLA's `scripts/build_torch_xla.sh` defaults to a moving
branch and can bypass the workspace pins.

## Run the profiler

See [capture and export](profile-capture.md) for workflows. `tt-profile`
and `python -m profiler` share an entry point. `tt-profile options` lists
models and allowed settings as JSON. `run --json` streams one event per
line; the `run` event gives the absolute `path`. Check stderr and exit status.

### Compiler settings

TT-Sim verifies requested options against the installed backend and PJRT
plugin. Graph and device constraints still apply. Omit a setting to keep
the compiler default; use `--no-…` to disable a boolean. Preset keys use
underscores. Check the [emitted graph and dispatches](profile-analysis.md#optimisations).

| Capture or compiler option | Effect and constraints |
|---|---|
| `--optimization-level 0/1/2` | Baseline, optimiser with convolution weight preparation, or additional memory layout analysis. Pattern fusion can run at level 0. |
| `--fx-fusion`, `--composite-ops` | TT-XLA frontend fusion and composite handling, both on by default. Fusion can change source attribution. |
| `--aot-autograd`, `--lazy-execution` | AOTAutograd defaults on; disabling it requires inference. Lazy execution defaults off and requires metadata-mode inference. |
| `--const-eval`, `--const-eval-cpu` | Precompute constant subgraphs; CPU evaluation is the default. |
| `--const-eval-inputs-to-system-memory` | Move constant inputs to system memory by default. Requires constant evaluation. |
| `--permute-matmul-fusion` | Fold eligible transposes into matmul or linear operations. TT-XLA defaults this on. |
| `--conv-multiply-fusion` | Fold constant channel scales into convolutions and enable inference BatchNorm decomposition. TT-XLA defaults this off. |
| `--d2m-fusion` | Generate kernels for eligible elementwise chains at level 1 or 2. Off by default; [known simulator failures](optimisations.md#native-compiler-optimisations). |
| `--dram-saving` | Experimental TT-NN memory management; check peak memory and extra transfers. |
| `--maximum-performance` | Workbench preset: level 2, HiFi4, FP32 accumulation, FX fusion, composites, CPU constant evaluation, transpose/matmul, Conv + scale and D2M fusion. Explicit flags override it. |
| `--weight-dtype bfp_bf8/bfp_bf4` | Convert eligible matrix or linear weights to block float for BF16 inference. Tile restrictions apply. |
| `--nhwc-input` | Workbench packs image inputs on CPU for inference and restores logical NCHW order inside the graph. `input_packing.host_ns` is separate from device span. |
| `--compiler-perf-metrics` | Write estimates to `reports/compiler/estimates_*.json`. Collect diagnostics separately from timings. |
| `--profiler-program-support-count N` | Override device profiler buffer count for benchmark or full captures. Larger buffers use more host RAM. |

The following [optional controls](../patches/performance/README.md) require
`--patch compiler-controls`. Use level 2 except where noted.

| Control | Effect |
|---|---|
| `--eltwise-activation-fusion` | Fuse eligible unary activations into binary operations such as residual adds. Also available below level 2. |
| `--optimizer-decision-trace` | Record layout and spill decisions in `reports/compiler/decisions/` at level 1 or 2. |
| `--row-major-layouts`, `--max-legal-layouts`, `--l1-usage-percent` | Consider row-major layouts, vary search breadth (default 64) and tensor L1 cap (default 95%). |
| `--conv-tuning` | `act-buffer`, `weights-buffer`, `both-buffers`, `full-inner` on block shards, or `reuse` on height shards. Reuse disables double buffering. |

These level 2 options require `--patch compiler-controls --patch phase4-controls`:

| Control | Effect |
|---|---|
| `--conv-full-inner` | Combine full reduction depth on block shards with double buffering. |
| `--conv-block-height`, `--conv-width-divisor` | Request heights of 32/64/128/256 elements or divisors of 1/2/4 on eligible width shards. Check effective block sizes. |
| `--conv-split-reader`, `--conv-halo-reallocation` | Override reader splitting on height shards or reallocation after halo preparation. |
| `--conv-shards` | Prefer `block`, `height` or `width` among legal layouts. Workbench `auto-grid` ranks estimated tile work and reshard cost for BF16 HiFi4. |
| `--optimizer-beam` | Retain 4, 8, 16 or 32 layouts per operation (default 8). |

### Precision on Blackhole

- `--precision bfloat16` (TT-Sim default) or `float32` (CPU default) selects
  model, input and eager reference dtype.
- `--math-fidelity lofi/hifi2/hifi3/hifi4` requests one to four matrix multiply
  phases. `ttnn_default` lets each operation choose.
- `--fp32-acc` requests FP32 destination registers. Intermediate storage and
  reload depend on the kernel. The [matrix engine](https://github.com/tenstorrent/tt-metal/blob/d04395ed862b4c65eb6877000c40200f456cb74e/docs/source/tt-metalium/tt_metal/advanced_topics/fp32_accuracy.rst)
  aligns products in groups of eight, so rounding can still differ.

Level 0 requests HiFi4 and FP32 accumulation. Levels 1 and 2 can delegate
to the operation. Set both explicitly for matched comparisons.

### ResNet-18 inference

Use the [ResNet-18 inference preset](../benchmarks/presets/resnet18-inference.json)
or pass `--forward-only` to an individual run. The model uses seeded random weights and 1,000 classes.
Native training checks logits, input gradients and all 62 parameter gradients.
The final BatchNorm sees eight samples per channel at 64×64 and two at 32×32,
where rounding can amplify gradient differences. TT-Sim backward is experimental.

### Backward path and numerical gates

`--backward native` uses original autograd. For `tiny_cnn` and `single_conv`,
`--backward matmul` rewrites batch-one, ungrouped, bias-free 1×1 convolution
gradients as `Wᵀ @ dy` and `dy @ xᵀ` with flattened spatial dimensions.
This can bypass a reader buffer limit but changes the measured work.

| Precision | `--atol` | `--rtol` | `--relative-l2` |
|---|---:|---:|---:|
| `float32` | 1e-5 | 1e-5 | 1e-5 |
| `bfloat16` | 0.125 | 0.05 | 0.04 |

Every tensor must match shape, be finite and pass both `allclose` and relative
L2 checks. Rankings require default tolerances. The separate
[training quality rating](profile-analysis.md#checks-and-training-quality)
cannot override a mismatch.

## Trace Explorer

```bash
uv run tt-explorer-ui RUN_ID --step 1 --phase backward --module conv1
uv run tt-explorer-ui /path/to/run --view chip
```

In **Runs**, open a folder (Ctrl+O), [capture a profile](profile-capture.md#capture-from-trace-explorer)
(Ctrl+N), or select a baseline and candidate. Right-click a run for its
configuration, previous attempts, [archive](profile-capture.md#archive-saved-runs)
or export. **Delete** permanently removes the selected folders, including
all models of a selected suite. **← Runs** restores the dashboard selection.

![A PyTorch layer traced through compiler IR to its kernels](images/operation-path.png)

Use Left/Right to step, Home/End to jump, Ctrl+F to search and Ctrl+1/2/3
to toggle Operations, Inspector and Timeline. Panes share the selected
operation and retain independent zoom, pins and views. **Steps** spaces
calls evenly; **Cycles** preserves dispatch spans and gaps where available.

| View | Use it to |
|---|---|
| [Op path](profile-analysis.md#op-path) | Follow a model, layer or operation through compiler stages. Dashed links share markers. Double-click for source; local kernel revisions may differ from the capture. |
| Data flow | Inspect FX, AOT and MLIR operands. Ctrl+wheel zooms. |
| Memory chart | Compare logical sizes, padding and live allocations. Tracked pools can omit scratch and circular buffers. |
| [Checks](profile-analysis.md#checks-and-training-quality) | Inspect tensor errors, gradients, probes and logs, including partial captures. |
| [Optimisations](profile-analysis.md#optimisations) | Right-click the trace title for requested settings, actual dispatches, layer bottlenecks and device span. |

### Performance and export

Use **Performance** to rank calls by step, pass, layer, operation or kernel.
Check [coverage and units](profile-analysis.md#timeline-performance-pane).
Right-click the trace title to [compare operations](profile-analysis.md#compare-an-optimization).
Ctrl+E [exports the filtered selection](profile-capture.md#export-a-saved-run).

### Chip, NoC traffic and data sources

Full TT-Sim captures include `traces/noc/noc_trace*.json` and the SoC descriptor.
Choose **Physical routes** for modelled hops, **Shared routes** for links used
by several flows or **Direct connections** for endpoints. Hover to trace a
flow, click to pin, select commands in the inspector and press Esc to clear.
Scroll to zoom, middle-drag to pan and press F to fit.

Select **Both NoCs → Heat mode** for [Dual NoC or imbalance](profile-analysis.md#comparing-noc-0-and-noc-1).
Use `--link 1:0,10:0,9` to pin a directed hop, `--link-capacity` for assumed
B/tick and `--clock-mhz` for [clock-scaled estimates](profile-analysis.md#timing-and-link-filters).

## Experiment outputs

Each `output/runs/single/RUN_ID/` or [suite capture](profile-capture.md#suite-files)
contains `manifest.json` (settings, hashes, status and benchmark samples),
`inputs/`, `tensors/`, `graphs/`, `traces/`, `logs/` and `reports/`.
`generated/` holds optional kernel inventories. Start with `reports/summary.md`.

| Report | Contents |
|---|---|
| `comparison.json` | Per-tensor numerical checks |
| `events.json`, `groups.json` | Individual calls and groups by step, phase and module |
| `associations.json`, `lowering.json` | Event-to-node links, IR locations and surviving source markers |
| `runtime.json`, `kernels.json` | Runtime locations and kernel sources grouped by compiled name |
| `noc.json`, `optimisations.json` | Traffic, modelled links and compiler evidence where available |

`traces/phases.jsonl` records synchronised host times. For setup failures
(`stage: "setup"`), check `logs/setup.log`. Unavailable measurements stay empty.
Version 2 manifests separate `warmup_steps`, `measured_steps` and `total_steps`.
Version 1 `steps` included warm-up. Use `tt_trace.artifacts.step_counts` and
`saved_profile` to read both formats.

## Python API

The CLI and desktop share the [profiler API](../projects/profiler/src/profiler/api.py).

```python
from profiler.api import Cancellation, ProfileRequest, run_profile

request = ProfileRequest(experiment="tiny_mlp", backend="cpu", steps=2, backward="none")
token = Cancellation()
result = run_profile(request, on_progress=print, cancelled=token)
print(result.status, result.path)
```

`catalog()` lists static options; `resolve_job()` validates without launching.
`run_profile()` also accepts a preset, suite, manifest or `SuiteRerun(suite_id,
("tiny_cnn",))`. Suite callbacks can run concurrently. From another thread,
call `token.cancel()` or `token.cancel("tiny_cnn")`. Invalid requests raise
before capture. On `DirtySources`, seek consent before retrying with
`allow_dirty=True`. See [result codes](profile-capture.md#check-the-capture).

### Adding a model

Register a `ModelSpec` in the [catalogue](../models/src/tt_experiments/__init__.py)
beside the implementation. Set `channels` for images or `tokens` for sequences.
The first size and backward path are defaults. Use `CapturePolicy` for RAM,
profiler buffers and warnings; set `serial_training=True` for heavy training.

### Run one project independently

```bash
uv run --locked --isolated --no-dev --package tt-trace-explorer tt-explorer-ui /path/to/run
uv run --locked --isolated --no-dev --package tt-profiler tt-profile run tiny_cnn
```

`uv run tt-profile build packages` builds distributions under `output/dist/`.
`uv run tt-profile build viewer` creates `output/dist/trace-explorer` for
offline use without Python. It resolves runs and kernel sources relative to
the launch directory. `--screenshot FILE` renders a PNG and exits.
