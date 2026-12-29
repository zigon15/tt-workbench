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

Start from a clean Git checkout. In [grouped worktrees](docs/setup.md#grouped-worktrees),
`main` launches benchmarks in [isolated `bench`](docs/campaigns.md#isolated-execution).
Use `candidate` for local experiments. `--allow-dirty` permits local changes for one
invocation in the current checkout. Review saved diffs before sharing.

## Guides

- [Simulator setup](docs/setup.md) · [Projects](projects/README.md) · [Models and input sizes](models/README.md)
- [Benchmark tiers](benchmarks/README.md#benchmark-tiers) · [Campaigns](docs/campaigns.md) · [Measurement limits](docs/campaigns.md#measurement-limits)
- [Optimisations and results](docs/optimisations.md) · [Compiler patches](patches/README.md)
- [Next steps](docs/roadmaps/next_steps.md)

![Trace Explorer showing network traffic from a simulated Blackhole run](docs/images/blackhole-noc.png)
