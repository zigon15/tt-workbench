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

New profiles default to native backward. For ResNet-18, run
`uv run tt-profile run resnet18 --backend cpu --steps 1`.
Training uses two images per batch for BatchNorm.

## Trace Explorer

[Trace Explorer](trace-explorer/) opens the **Runs** dashboard. Search by model,
commit or branch. Select **Set baseline**, choose another run and inspect each
model's measured steps, medians, ranges and regression flags. The history chart
follows the selected model, phase and metric. **Export history** includes every
metric in JSON and CSV for matching runs. **Open trace** loads one capture.
Right-click a run or model for actions. Use Ctrl or Shift to select several
runs for export or deletion. **Delete** asks for confirmation before permanently
removing the selected folders, including all models in a selected suite.
Browsing and comparison work offline. Use **File → Saved runs**
to switch runs or **File → Open run folder** (Ctrl+O) to browse for a run.
**File → New profile**
(Ctrl+N) opens the optional profiler. Enable **Select multiple models** for
Tiny CNN, Tiny MLP, AlexNet, ResNet-18, Residual CNN, Encoder-decoder CNN,
Simple Transformer and Vision Transformer (ViT).
The profiler checks and builds the local stack once before launching isolated
simulators. Captures require the profiler in the viewer's Python environment.
The standalone viewer remains usable offline. Use one worker for host timing. Starting a capture closes
the current trace and shows progress above live logs. Completed runs open
automatically. After cancellation or failure, use **Open partial trace** when available.
Use **File → Duplicate and edit** to modify a copy or **File → Compare with…** to select
a baseline and export differences in totals, operation groups and settings.
See [profile presets](../docs/profile-capture.md#capture-from-trace-explorer).

Select an operation to see its graph, source and numerical checks.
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
memory, padding, core participation and NoC traffic. `flows.csv` groups repeated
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
