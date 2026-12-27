# Benchmarks

Campaigns run ordered suites of [models](../models/README.md) on Blackhole
TT-Sim. Each stage selects a preset or earlier results and saves captures
and reports in `output/runs/`.

## Capture and compare

After [workspace setup](../README.md#quick-start), preview a campaign without
starting workers:

```bash
uv run tt-profile campaign validate benchmarks/campaigns/resnet18-campaign.json
```

See [simulator setup](../docs/setup.md)
and [campaign rules](../docs/campaigns.md). Check the
[measured results](../docs/optimisations.md) before repeating a search.

## Campaigns

| Campaign | What to compare |
|---|---|
| [Aligned TT-XLA BatchNorm](campaigns/alignment-xla.json) | One native backward step against [eager CPU statistics and gradients](../docs/stack-alignment.md#matched-validation). |
| [ResNet-18 inference](campaigns/resnet18-campaign.json) | Standard build, executor, fidelity, input layout, compiler and convolution settings. The 64×64 searches require `infer-64--native`; the 224×224 spatial search requires an eligible level 2 result. Verify finalists with one worker. |
| [JIT cache](campaigns/jit-cache-validation.json) | Temporary vs stable paths, cold vs warm caches and concurrency. Compare JIT hits, RSS, capture time and device cycles separately. |
| [Residual guard](campaigns/residual-guard-validation.json) | Nine fixed ResNet-18 inference cases per build. Check the 32×32 level 2 shard failure and both final residual adds. |
| [Residual guard coverage](campaigns/residual-guard-coverage.json) | Other affected CNN inference and native backward cases. Count the shared 64×64 inference pair once. |
| [Layout safety](campaigns/layout-safety-validation.json) | Residual guard plus layout candidates; [reproducers and results](../patches/candidates/layout-safety/README.md). |
| [ReLU diagnostics](campaigns/relu-diagnostics.json) | Compare [activation masks and local gradients](../docs/campaigns.md#relu-probes) without device timing. |
| [Large filter](campaigns/large-filter-validation.json) | Standard, layout and AlexNet filter-gradient builds; check lost timing markers. |
| [Reduction shards](campaigns/reduction-shards-validation.json) | Isolate the AlexNet bias reduction with timing and no detailed NoC. |
| [Training forward](campaigns/training-forward-validation.json) | `layout` → `roundtrip` isolates the BF16 cast guard; `roundtrip` → `precise` adds optional arithmetic. Probes only. |
| [Native gradients](campaigns/native-gradient-validation.json) | Includes all three reduction-shard stages. Adds `roundtrip`, ResNet-18 `forward` and combined `ordered` with timing and no probes. |

## Suite presets

For individual experiments, pass a JSON file to `tt-profile suite --config`.
Campaigns reference these paths relative to the campaign file.

- ResNet-18: [inference](presets/resnet18-inference.json), [native backward](presets/resnet18-native.json),
  [precision](presets/resnet18-precision.json), [compiler options](presets/resnet18-options.json),
  [cache peers](presets/resnet18-cache-peers.json).
- CNN validation: [residual guard](presets/residual-guard-workloads.json),
  [filter gradients](presets/large-filter-workloads.json), [training forward](presets/training-forward-workloads.json).

The [archive](archive/README.md) preserves the original scripts and estimates.
