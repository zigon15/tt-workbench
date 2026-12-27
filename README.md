# TT Workbench

Profile PyTorch models on a CPU or a simulated Tenstorrent Blackhole chip.
[Trace Explorer](projects/README.md#trace-explorer) runs model suites, compares
Git revisions and follows layers from PyTorch to device kernels and network traffic.

## Quick start

On Linux x86-64, install [uv](https://docs.astral.sh/uv/) and run these commands
from the repository root. This CPU example needs no Tenstorrent hardware or
simulator.

```bash
uv sync --locked
uv run tt-profile suite --models tiny_cnn tiny_mlp --backend cpu --workers 2
uv run tt-explorer-ui
```

Start from a clean Git checkout. For a local experiment, explicitly pass
`--allow-dirty` or enable **Allow dirty working trees** in **New run** (Ctrl+N).
Select a run on the dashboard, then choose a model and **Open trace**.

- [Projects](projects/README.md) — how each program works and how to run it.
- [Models](models/README.md) — PyTorch workloads, input shapes and capture policies.
- [Benchmarks](benchmarks/README.md) — suite presets and campaigns for performance and correctness checks.
- [Simulator setup](docs/reference.md#blackhole-simulator-and-tt-xla) — capture device kernels and network-on-chip traffic.
- [Reference](docs/reference.md) — workspace layout, run files, viewer controls and build options.

![Trace Explorer showing network traffic from a simulated Blackhole run](docs/images/blackhole-noc.png)
