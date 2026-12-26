# Projects

Run the examples from the **repository root** on Linux x86-64. Install
[uv](https://docs.astral.sh/uv/) and run `uv sync --locked` once to set up
Python 3.12 and both projects.

## Profiler

[The profiler](profiler/) runs a PyTorch model with reproducible inputs on the
CPU or Blackhole simulator. It records operations, checks results against a CPU
reference and saves the traces and a report in `output/runs/<experiment>/<run-id>/`.

```bash
uv run tt-profile run tiny_cnn --backend cpu
```

Open `reports/summary.md` in the printed run directory. For an interactive
menu, run `uv run tt-profile` in a terminal. To capture device kernels and
network transfers, complete the [simulator setup](../docs/reference.md#blackhole-simulator-and-binary-tt-xla)
and run:

```bash
uv run tt-profile run tiny_cnn --backend ttsim --backward matmul --noc
```

This example can [fail the BF16 gradient checks](../docs/reference.md#backward-path-and-numerical-gates)
with exit code 2. You can still inspect the trace.

For [ResNet-18 inference](../docs/reference.md#resnet-18-inference), capture one
step and select **Core utilization · %** in the viewer's timeline menu:

```bash
uv run tt-profile run resnet18 --backend ttsim --steps 1 --noc
uv run tt-explorer-ui --view chip
```

## Trace Explorer

[Trace Explorer](trace-explorer/) opens saved runs offline. **New profile**
(Ctrl+N) launches the optional profiler in the background. Select a workload,
choose TT-Sim for compiler controls, then run or copy the CLI command.
Use the menu beside **New profile** to duplicate a run or **Compare with…**
a baseline and export differences in totals, operation groups and settings.
See [profile presets](../docs/profile-capture.md#capture-from-trace-explorer).

Select an operation to see its graph, source and numerical checks.
For simulator runs captured with `--noc`, open **Chip / NoC** to inspect
transfers between cores and memory.

The timeline's **Performance** box summarizes matching calls. Filter by
step, pass, layer or search to compare cycles, data moved, ops per byte and
ops per cycle. Hover over a value marked `*` to check coverage.

From a desktop session, open the latest run or pass a specific run directory:

```bash
uv run tt-explorer-ui
uv run tt-explorer-ui /path/to/run
```

To export statistics from the latest run without opening a window:

```bash
uv run tt-explorer-ui --export output/stats.zip
```

The ZIP includes `report.json`, `totals.csv` and tables for compute, cycles, throughput,
memory, padding, core participation and NoC traffic. The [chart metric guide](../docs/profile-analysis.md#metric-meanings)
maps each plot to its export fields, units and calculation.

See [viewer controls](../docs/reference.md#trace-explorer) or
[run either project independently](../docs/reference.md#run-one-project-independently).
