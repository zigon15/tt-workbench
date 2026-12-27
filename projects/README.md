# Projects

Start with the [workspace setup](../README.md#quick-start) on Linux x86-64.
You can also [run either project independently](../docs/reference.md#run-one-project-independently).

## Profiler

[tt-profile](profiler/) runs a [PyTorch model](../models/README.md) on CPU or
[Blackhole TT-Sim](../docs/reference.md#blackhole-simulator-and-tt-xla).
It records calls, checks tensors against eager CPU execution at the selected
precision and saves traces under `output/runs/`. Start with `reports/summary.md`
in the printed directory.

```bash
uv run tt-profile run tiny_cnn --backend cpu
```

[Capture and export](../docs/profile-capture.md) · [Campaigns](../docs/campaigns.md) · [Python API](../docs/reference.md#python-api)

## Trace Explorer

[tt-explorer-ui](trace-explorer/) reads saved runs offline. Choose a model in
**Runs** and open its trace. **Op path** connects PyTorch layers to compiler
operations and kernels. **Chip / NoC** shows recorded transfers and modelled
routes for full simulator captures. Use **New run** with the profiler installed.

```bash
uv run tt-explorer-ui
uv run tt-explorer-ui RUN_ID --export output/stats.zip
```

The headless export includes all chart series for the selected calls in JSON
and CSV, including hidden series. **Export history** covers matching runs.
See [viewer controls](../docs/reference.md#trace-explorer) and the
[metric and export guide](../docs/profile-analysis.md#metric-meanings).
