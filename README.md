# TT Workbench

Profile PyTorch models on a CPU or a simulated Tenstorrent Blackhole chip.
The [profiler](projects/README.md#profiler) records training or inference runs.
[Trace Explorer](projects/README.md#trace-explorer) opens the saved traces so you
can follow a layer from PyTorch to device kernels and inspect network traffic.

## Quick start

On Linux x86-64, install [uv](https://docs.astral.sh/uv/) and run these commands
from the repository root. This CPU example needs no Tenstorrent hardware or
simulator.

```bash
uv sync --locked
uv run tt-profile run tiny_cnn --backend cpu
uv run tt-explorer-ui
```

The profiler prints the path to `reports/summary.md`. On a desktop you can
also start with `uv run tt-explorer-ui` and choose **New profile** (Ctrl+N).
Use its menu to rerun a capture, change compiler settings or compare runs.

- [Projects](projects/README.md) — how each program works and how to run it.
- [Simulator setup](docs/reference.md#blackhole-simulator-and-binary-tt-xla) — capture device kernels and network-on-chip traffic.
- [Reference](docs/reference.md) — workspace layout, run files, viewer controls and build options.

![Trace Explorer showing network traffic from a simulated Blackhole run](docs/images/blackhole-noc.png)
