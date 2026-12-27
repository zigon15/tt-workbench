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

## Guides

- [Capture a profile](docs/profile-capture.md) · [Models and input sizes](models/README.md) · [Simulator setup](docs/reference.md#blackhole-simulator-and-tt-xla)
- [Use Trace Explorer](docs/reference.md#trace-explorer) · [Interpret metrics and exports](docs/profile-analysis.md)
- [Run campaigns](docs/campaigns.md) · [Benchmark presets](benchmarks/README.md) · [Optimisation results](docs/optimisations.md)
- [Projects](projects/README.md) · [Build and API reference](docs/reference.md) · [Compiler patches](patches/README.md)
- [Next steps](docs/roadmaps/next_steps.md)

![Trace Explorer showing network traffic from a simulated Blackhole run](docs/images/blackhole-noc.png)
