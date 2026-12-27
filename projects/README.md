# Projects

Run the examples from the **repository root** on Linux x86-64. Install
[uv](https://docs.astral.sh/uv/) and run `uv sync --locked` once to set up
Python 3.12 and both projects. New captures require a clean Git checkout;
`--allow-dirty` records local changes for one invocation.

## Profiler

[The profiler](profiler/) runs a PyTorch model with reproducible inputs on the
CPU or Blackhole simulator. It records operations, checks results against eager
CPU execution at the same precision and saves traces and reports in
`output/runs/single/` or `output/runs/suites/`.

```bash
uv run tt-profile run tiny_cnn --backend cpu
uv run tt-profile suite --models tiny_cnn tiny_mlp --warmup 1 --steps 3 --workers 2
```

Open `reports/summary.md` in the printed run directory. To repeat a capture,
use `uv run tt-profile run --config /path/to/run/manifest.json`. The
[Python API](../docs/reference.md#python-api) accepts the same settings. For command help,
run `uv run tt-profile`. To capture device kernels and
network transfers, complete the [simulator setup](../docs/reference.md#blackhole-simulator-and-tt-xla)
and run:

```bash
uv run tt-profile run tiny_cnn --backend ttsim --backward matmul --noc
```

This example can [fail the BF16 gradient checks](../docs/reference.md#backward-path-and-numerical-gates)
with exit code 2. You can still inspect the trace.

For [ResNet-18 inference](../docs/reference.md#resnet-18-inference), capture one
step and select **Core utilization · %** in the viewer's timeline menu:

```bash
uv run tt-profile run resnet18 --backend ttsim --steps 1 --noc --forward-only
uv run tt-explorer-ui --view chip
```

Suites request six workers within the memory budget. For [adaptive scheduling](../docs/profile-capture.md#adaptive-workers)
add `--adaptive-workers --workers 10 --ram-target 80`. TT-Sim runs AlexNet
and ResNet-18 training alone. Leave the worker timeout blank for unlimited
execution. Use `--workers 1` for final verification and comparable host
times. New profiles default to native backward. For ResNet-18, run
`uv run tt-profile run resnet18 --backend cpu --steps 1`.
ResNet-18 defaults to 64×64 images. Training uses two images per batch for
BatchNorm. Use `--size 32` or `--size 224` to select another resolution.

## Trace Explorer

In **New run → TT-Sim → TT-XLA**, choose **Reference** (default) or
**Aligned**. The [aligned stack](../docs/stack-alignment.md) uses Crank's
compiler and runtime revisions. Each suite uses one stack. Runs can be
searched by stack, and comparisons flag stack mismatches.

For experimental [TT-Crank captures](../docs/crank.md), select **TT-Sim →
TT-Crank** in **New run**. Choose eager, regional or compiled execution.
Search Runs by frontend or execution mode. The Op path shows ATen calls
when eager dispatches have source markers. Both JSON and CSV exports include
these calls.

In **Runs → Campaigns** load a [campaign](../docs/campaigns.md), monitor
stages and worker activity, open a suite, pause, resume or export. Closing
the viewer leaves background campaigns running.
In **New run**, enable **Adaptive workers** and set the RAM target and
concurrency cap. The capture window and campaign monitor show live CPU
and RAM usage, worker counts and scheduling decisions.
**Leaderboard** ranks comparable trials on standard and patched builds separately. Pin
a reference, inspect exclusions, export a winner or rerun it.
**Compiler → Design sweep** previews combinations and exclusions before
creating an ordinary suite or appending it to a campaign.
Right-click the trace title and choose [Optimisations](../docs/profile-analysis.md#optimisations)
to inspect dispatch settings, compiler arguments and IR evidence.
Inspect **Bottlenecks**, **Layers** and **Device span** for measured costs,
overlap and gaps. **Compare operations** also lists layer and IR changes.

See the [optimisation overview](../docs/optimisations.md) for native compiler
settings, Workbench patches and measured ResNet-18 results.

Use `tt-profile suite --compiler-sweep baseline --screen` to
[search the standard build](../docs/profile-capture.md#find-the-fastest-unpatched-baseline).
**Compiler → Maximum performance** also enables experimental D2M fusion,
which failed on the pinned Blackhole simulator. `tt-profile best SUITE_ID`
prints a reusable preset for the fastest passing variants. Requested compiler
diagnostics appear in the run summary and trace ZIP.
Choose **Benchmark** for device cycles without detailed NoC traffic. In
**Runs**, use **Confirm fastest variants…** or `tt-profile suite --confirm ID`
to repeat the shortlist with up to six concurrent full traces. Repeat
`--compiler-sweep` to share worker slots across compatible searches.
See [screening](../docs/profile-capture.md#screen-and-confirm-inference-variants).

[Trace Explorer](trace-explorer/) opens the **Runs** dashboard. Search by model,
commit or branch. Select **Set baseline**, choose another run and inspect each
model's measured steps, medians, ranges and regression flags. The history chart
follows the selected model, phase and metric. **Export history** includes every
metric in JSON and CSV for matching runs. **Open trace** loads one capture.
In a suite, Ctrl-click or Shift-click model rows and choose **Rerun in suite**
to capture them again with the current code. The dashboard and history exports
use the latest attempt for each model. Right-click a model to open or compare
[previous attempts](../docs/profile-capture.md#rerun-models-in-an-existing-suite).
Use **← Runs** to return to the same selection, filters, baseline and scroll
position. Right-click a run or model for **View configuration** and other
actions. Use Ctrl or Shift to select several runs for export, archiving or
deletion. **[Archive](../docs/profile-capture.md#archive-saved-runs)** frees
space while retaining comparisons, checks and history. Preview with
`uv run tt-profile archive RUN_ID --dry-run`.
**Delete** asks for confirmation before permanently
removing the selected folders, including all models in a selected suite.
Browsing and comparison work offline. **Open folder** (Ctrl+O) opens a saved
run or suite. **New run** (Ctrl+N) defaults to TT-Sim with NoC capture, up to six
workers and native training for Tiny CNN, Tiny MLP, AlexNet, ResNet-18,
Residual CNN, Encoder-decoder CNN, Simple Transformer and Vision Transformer
(ViT). Clear **Select multiple models** to configure a single model.
The profiler checks and builds the local stack once before launching isolated
simulators. Captures require the profiler in the viewer's Python environment.
The standalone viewer remains usable offline. Use one worker for host timing. Starting a capture closes
the current trace and shows stage, elapsed time, last activity and peak host
RSS above live logs. Cancel individual rows or the entire suite. Completed runs open
automatically. After cancellation or failure, use **Open partial trace** when available.
Use **Duplicate and edit** on the dashboard to modify a copy. Right-click the
trace title and choose **Compare operations** to compare filtered traces and
export differences in totals, operation groups and settings.
In **New run**, click **+** beside a model to copy its settings. Set **Math
fidelity** on each TT-Sim row or use **Options…** for precision and compiler settings.
Right-click a result and choose **Compare with variant**. The
[CLI and UI](../docs/profile-capture.md#compare-variants-of-a-model) share
presets, variant IDs, rerun history and exports.
Select [Optional patches](../docs/profile-capture.md#test-optional-patches)
to share candidate fixes and performance experiments in one isolated
patched build across the suite. Compare it with a
baseline suite on the standard build using the same settings. **Runs** shows
patch names, categories and hashes.
See [profile presets](../docs/profile-capture.md#capture-from-trace-explorer).

Select an operation to see its graph, source and numerical checks.
**Runs** shows strict checks and provisional **Training quality** separately.
In **Checks**, sort parameter gradients by cosine similarity, norm ratio or
opposite signs. The step table shows overall agreement and the lowest cosine
parameter. [Rating thresholds](../docs/profile-analysis.md#checks-and-training-quality)
leave the numerical pass/fail result unchanged.
For native training, enter a module pattern in **Checks & runtime → ReLU probes**
to inspect [activations, masks and local gradients](../docs/profile-analysis.md#relu-probes)
in **Checks**. These diagnostic captures are excluded from rankings.
**Op path** opens in **Model** scope. Follow a pass from PyTorch layers to
runtime calls and kernels. Select a layer and choose **Layer** to focus on it.
Hover over menu options in **Op path** and **Chip / NoC** for explanations.

For simulator runs captured with `--noc`, open **Chip / NoC** to inspect
reads and writes. **Physical routes** shows modeled router hops, **Shared routes**
isolates links used by multiple flows and **Direct connections** connects
sources to receivers. Arrow width defaults to data volume;
heat shows modeled link pressure, or shared flows without timing. Hover a tile
for its traffic or a lane to trace a flow from the source circle to the
receiving arrowhead. Click to pin and choose a flow in the inspector.
**Esc** clears the pin.
With **Both NoCs** selected, open **⚙ → Heat mode** to see both networks
on one overlay (**Dual NoC**) or highlight the difference (**NoC imbalance**).
Hover a router to compare the two networks.

The timeline's resizable **Performance** pane summarizes matching calls. Filter by
step, pass, layer or search to compare cycles, data moved, ops per byte and
ops per cycle. Hover over a value marked `*` to check coverage.
The timeline and exports exclude identified compiler mock meshes and their
memory pools. Hover over the TT-Sim badge to see the excluded dispatch count.

From a desktop session, open the dashboard or pass a run or suite directory:

```bash
uv run tt-explorer-ui
uv run tt-explorer-ui /path/to/run
```

To export statistics from the latest run without opening a window:

```bash
uv run tt-explorer-ui --export output/stats.zip
```

The ZIP includes `report.json`, `totals.csv`, all three Op path views in
`op_path.csv` and tables for compute, cycles, throughput,
memory, padding, core participation and NoC traffic. Trace and history ZIPs
include `checks.csv` and `gradient_steps.csv` alongside the JSON results.
`flows.csv` groups repeated
transfers. Link, endpoint pair and tile tables include hidden metrics,
per-network values and differences.
The pinned link timeline and exported link rows use the same payload totals.
`operations.csv` and `report.json` include both NoC payload rates in B/tick,
even when the stacked chart is hidden.
Per-core live L1 is available only when the allocation trace includes core coordinates.
The [chart metric guide](../docs/profile-analysis.md#metric-meanings)
maps each plot to its export fields, units and calculation.

See [viewer controls](../docs/reference.md#trace-explorer) or
[run either project independently](../docs/reference.md#run-one-project-independently).
