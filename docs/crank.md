# TT-Crank on Blackhole TT-Sim

TT-Crank registers a `tt` PyTorch device and lowers operations directly to
TTIR. Workbench runs it in an isolated worker. The host still generates the
eager CPU reference and reads the results in Trace Explorer.

## Build and run

Use Linux x86-64, Python 3.12, uv, Git, rootless Podman, CMake, Ninja and a
host C++ toolchain. The initial build downloads the TT-MLIR CI image, source
dependencies, a CPU PyTorch wheel and the Blackhole simulator. Allow room
for a full TT-Metal and TT-MLIR build. Run from the repository root:

```sh
uv sync --locked
uv run tt-profile build crank
uv run tt-profile smoke --frontend crank
uv run tt-profile run tiny_mlp --backend ttsim --frontend crank --steps 1
uv run tt-explorer-ui
```

`build crank` uses the [shared lock](../revisions.aligned.lock) and the
TT-MLIR and TT-Metal entries of the [aligned series](../patches/fixes/series.json).
The TT-XLA wheel adapter stays with XLA. Bootstrap checks the upstream pins,
submodules and patch hashes before compiling in `output/stacks/crank/`.
The build container defaults to two CPUs and 10 GiB (`JOBS` and
`CRANK_BUILD_MEMORY`). Crank uses PyTorch 2.10 and TT-Sim v1.10.8; the host
CPU reference uses the workspace's PyTorch 2.11. The run records both versions.

Each successful build records the ordered patch hashes, deterministic commits,
trees, image, requirements and library hashes. Before launching a worker,
Workbench reconstructs the expected trees offline and checks the build record.
Dirty checkouts, local replacement commits and stale artifacts block execution.
Rebuild after updating the shared series. Older snapshots retain their own
source locks and require the corresponding installation for exact replay.

Smoke checks the simulator mapping, Blackhole architecture and a BF16
addition with strict CPU fallback detection. The first check also builds
matching Tracy 0.14.1 host tools. The standard TT-XLA checkout, Python
environment, firmware overlays and Tracy tools stay separate.
See [shared backend verification](stack-alignment.md#shared-backend-verification)
for the strict output and gradient comparisons.

## Choose execution

In **New run**, choose **TT-Sim → TT-Crank**. For a single experiment clear
**Select multiple models**. The same `frontend` and `execution` fields are
available in `ProfileRequest`, presets, suites and campaigns.

| `--execution` | Behaviour |
|---|---|
| `eager` (default for Crank) | Call the model directly. PyTorch dispatches individual operations; Crank can compile and cache each one. No automatic fusion across separate calls. |
| `regional` | Allow Dynamo graph breaks with `fullgraph=False`. The compiler can optimize each captured region. Missing compiler lowerings can still fail the run. |
| `compiled` | Require a full Dynamo graph with `fullgraph=True`. |

Both compiled paths specialize to input shapes and use level 0. Upstream
[tests](https://github.com/tenstorrent/tt-mlir/blob/7dfb85863cb481b0ff32476ad47ee984f671acff/tt-crank/python/tt_crank/torch/testing.py)
flag level 1 crashes on TT-Sim. See the [compiled level 0 model checks](model-correctness.md#tt-crank-results)
for unsupported operators. Crank currently accepts BF16, inference or
native backward and minimal, device timing or full NoC capture. The native
initializer resets the runtime path; the worker mounts the verified BRISC
profiler source read-only at the path used for JIT compilation. This keeps
the checkout unchanged and prevents early host completion on slow dispatch.
TT-XLA compiler options are unavailable. Named memory pools require
matching Tracy allocation events and a successful `tracy-memory` export.
Suites use one worker because Crank writes cached binaries directly. Use
one TT frontend per suite or campaign.

### Candidate fixes

`tt-profile suite --frontend crank --candidate SET` and Trace Explorer's
**Optional patches** tab accept `crank-` candidate sets targeting `tt-mlir`
or `tt-metal`. Crank's Python frontend and native bindings live in `tt-mlir`.
Use `--execution compiled` to test graph lowering. Keep the verified
standard build as the control. One private copy under
`output/stacks/crank/cache/performance/` serves the suite. The cache key
includes the standard receipt and ordered patch hashes. Podman mounts the
copy at the original build paths. Smoke and workers use the selected tree
read-only. Replay retains the archived patch bytes. Crank copies are
outside automatic TT-XLA cache trimming.

### Exercise a graph break

`dynamic_mlp` reads an input mean with `.item()` and chooses whether to
negate the hidden tensor before ReLU. It is a single-run diagnostic outside the benchmark
suite. Compare regional capture against the eager CPU reference:

```sh
uv run tt-profile run dynamic_mlp --backend cpu --execution regional --steps 1
uv run tt-profile run dynamic_mlp --backend ttsim --frontend crank --execution regional --steps 1
```

CPU regional capture uses the existing FX/AOT graph recorder. Python code
between regions contributes to host time but has no graph node. To run
the opt-in simulator integration tests after building the stack:

```sh
TEST_CRANK=1 uv run pytest projects/profiler/tests/test_frontends.py -k device_capture
```

## Interpret a capture

- Eager captures save ATen calls in `graphs/{phase}_{step}.json`. Explicit
  markers identify dispatches inside a call. Missing module or source
  evidence, particularly in backward, can leave a dispatch unresolved.
  The ATen row groups dispatches within each step and phase. `calls` and
  `width` count dispatches, including repeats. `op_path.csv` and `op_path[]`
  retain hidden rows for the selected events.
- Compiled runs save FX and AOT graphs, the Crank artifact index under
  `graphs/crank/`, available TTIR and TT-NN files under `graphs/irs/` and
  Dynamo break reasons in `traces/graph_breaks.json`. Use `tt-profile
  compilation ID --json` for graph requests, cache hits and compile seconds.
  Graph capture alone does not establish device kernel fusion.
- A blocked CPU fallback stops the worker. Inspect `traces/fallbacks.json`
  and the worker log. Missing telemetry is unknown. Crank's blocking `.cpu()`
  readback is part of host timing, as is eager dispatch instrumentation.
  Compare like execution modes on the same stack.
- The existing backward workload checks forward output and gradients for
  fixed inputs and weights. It does not update parameters. Operator support,
  including training BatchNorm, is limited on this experimental frontend.

Omitting `--frontend` keeps CPU graph recording and TT-XLA full-graph
execution unchanged. Existing format 1 and 2 runs remain readable offline.
