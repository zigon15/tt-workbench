# ResNet-18 investigation archive

These scripts and [snapshots](results/) document the first Blackhole TT-Sim investigation. Use [Workbench presets and campaigns](../README.md) for new measurements and the [optimisation overview](../../docs/optimisations.md) for measured comparisons.

| Script | Historical purpose |
|---|---|
| `capture_ab.py` | Ran seven individual ResNet-18 inference captures. |
| `trace_stats.py` | Joined device kernel timings with NoC traffic to estimate per-operation costs and core usage. |
| `simulate_heuristics.py` | Modelled convolution sharding, tile padding and data movement for 32, 64 and 224 pixel inputs in inference and training. |
| `model_proposals.py` | Projected the cumulative effect of the P1–P6 optimisation proposals. |

The original optimised captures failed numerical checks. The projected 75–98% reduction in cycles was an estimate. `results/measured_runs.csv` predates the inference captures and lacks valid cycle timings. Running the scripts can overwrite snapshots: the archived sharding simulation selects different layouts for 53 of the 120 saved convolution cases.

If the original local traces are available, open them from the repository root after `uv sync --locked`:

```bash
uv run tt-explorer-ui --output output/investigation/resnet18_runs
```
