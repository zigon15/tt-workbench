# TT Workbench

Profile PyTorch models on a CPU or a simulated Tenstorrent Blackhole chip. [Trace Explorer](projects/README.md#trace-explorer) runs model suites, compares Git revisions and follows layers from PyTorch to device kernels and network traffic.

## Quick start

On Linux x86-64, install [uv](https://docs.astral.sh/uv/) and run these commands from the repository root. This CPU example needs no Tenstorrent hardware or simulator.

```bash
uv sync --locked
uv run tt-profile suite --purpose diagnostic --models tiny_cnn tiny_mlp --backend cpu --workers 2
uv run tt-explorer-ui
```

Use one [development checkout](docs/setup.md#checkout-and-output). TT jobs freeze a [source snapshot](docs/campaigns.md#isolated-execution) before queueing. Use `--experiment` for investigations and their controls. Review local files before including edits with `--allow-dirty`. See [investigation notes](notes.md).

## Guides

TT-XLA and TT-Crank use [one compiler revision lock](revisions.lock) and separate installations. Choose the frontend with `--frontend xla` or `--frontend crank`. See [frontend compatibility](patches/README.md#frontend-compatibility) for shared backend patches.

- [Simulator setup](docs/setup.md) · [Projects](projects/README.md) · [Models and input sizes](models/README.md)
- [Benchmark tiers](benchmarks/README.md#benchmark-tiers) · [Campaigns](docs/campaigns.md) · [Measurement limits](docs/campaigns.md#measurement-limits)
- [Optimisations and results](docs/optimisations.md) · [Compiler patches](patches/README.md)
- [Next steps](docs/roadmaps/next_steps.md) · [Known issues](docs/known_issues.md)

![Trace Explorer showing network traffic from a simulated Blackhole run](docs/images/blackhole-noc.png)
