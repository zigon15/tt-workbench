# Benchmarks

Campaigns run ordered suites of [models](../models/README.md) on Blackhole TT-Sim. Each stage selects a preset or earlier results and saves captures and reports in the [selected run store](../docs/setup.md#checkout-and-output).

## Quick correctness checks

Use `--experiment` and reuse matched controls from either store. Start with operator regressions. For CNN training, use the [layer checks](../tests/test_cnn_quick.py). If device evidence is missing, the [quick preset](presets/cnn-quick.json) provides a TT-Sim control:

```bash
uv run pytest -q tests/test_cnn_quick.py
uv run tt-profile suite --purpose verification --experiment --config benchmarks/presets/cnn-quick.json --no-patches
```

Reuse the preset with the [selected candidates](../AGENTS.md#patch-combination-approval) and their dependencies. It runs Residual CNN and one ResNet-18 block with native backward, one worker, one cold step, BF16, HiFi4 and FP32 accumulation at Performance level 1. It omits device timing and NoC. Use the original level and executor for configuration-specific defects and check the failing path in the IR. For example, isolate the last stride-2 projection:

```bash
uv run tt-profile suite --purpose verification --experiment --models resnet18_projection --backend ttsim --workers 1 \
  --steps 1 --capture-mode minimal --tt-mode default --optimization-level 1 \
  --math-fidelity hifi4 --fp32-acc --backward native --no-patches
```

Choose the smallest [layer diagnostic](../models/README.md#layer-diagnostics) that reproduces the issue. Follow the [correctness fix promotion criteria](../AGENTS.md#correctness-fix-promotion) for operator, layer and whole-model coverage. Add timing only once the numerical comparison is valid.

For Transformer weight gradients, use the [level 2 MLP preset](presets/transformer-mlp.json) with `--no-patches`. Repeat with `--no-permute-matmul-fusion` to isolate transpose folding. Check the emitted matmul attributes and input layouts against the [full-model dispatches](../docs/operator-results.md#level-2-transformer-gradients).

## Benchmark tiers

Launch official tiers from `main` after integrating meaningful changes. Use [the current mode priority](../docs/roadmaps/next_steps.md) for Focus and Tune. Each training capture runs forward and native backward on fixed weights and checks the outputs and gradients against eager CPU. It does not update parameters. Separate inference uses evaluation mode.

| Tier | TT frontend | Models and sizes | Default mode | Captures per configuration |
|---|---|---|---|---:|
| [Focus](presets/focus.json) (default) | XLA | Tiny MLP 128, Residual CNN 16×16, Simple Transformer 64 | Training | 3 |
| [Tune](presets/tune.json) | XLA | Focus plus Encoder-decoder CNN 32×32, ViT 32×32 and ResNet-18 64×64 | Training | 6 |
| Full | XLA, Crank or both (default) | All eight [benchmark models](../models/README.md#workloads) at default sizes | Always training and inference | 16 per frontend |

In Full, `--patch` applies to the selected frontend (XLA when both run). Use `--crank-patch` for Crank stages when both run. Each patched frontend receives [matched controls](../docs/campaigns.md#tier-comparisons).

Use **Tune** to verify the best changes from a group of Focus experiments. Reserve **Full** for milestones after several iterations. Check performance patches on ResNet-18 before expanding coverage and follow the [approval rules](../AGENTS.md#correctness-performance-and-precision-patches).

After [workspace setup](../README.md#quick-start), preview the default tier or a search without starting workers:

```bash
uv run tt-profile benchmark validate
uv run tt-profile benchmark validate tune
uv run tt-profile benchmark validate focus --inference-only --compiler-sweep baseline
uv run tt-profile benchmark validate full --frontend xla
```

After [simulator setup](../docs/setup.md), use `benchmark run` with the same selection. Only Full runs that include Crank require [TT-Crank setup](../docs/crank.md#build-and-run). In Trace Explorer, choose **Runs → Benchmarks → New benchmark**. Preview includes candidate settings, projected trials, RAM reservations and timing estimates where history covers the workloads.

New tiers use **Performance (default)** and [shared TT-XLA settings](../docs/campaigns.md#tier-comparisons) for every model. Choose **Diagnostics (metadata)** for source attribution. The [original Focus baseline](../docs/focus-results.md#focus-training-baseline) used `--tt-mode metadata --optimization-level 0`. The [executor comparison](../docs/focus-results.md#focus-executor-confirmation) shows how this can change backward work. Compare results within the same mode.

Use `tt-profile benchmark report ID` or **Compare** to review results. See [tier comparisons](../docs/campaigns.md#tier-comparisons) for controls, transfer checks and limitations. Check the [measured results](../docs/optimisations.md) before repeating a search.

## Campaigns

Use custom campaigns for investigations requiring other sizes, diagnostics or stage dependencies. Preview with `tt-profile campaign validate FILE`.

| Campaign | What to compare |
|---|---|
| Aligned correctness baseline · [XLA](campaigns/baseline-xla.json) and [Crank](campaigns/baseline-crank.json) | All eight models, inference and native training at levels 0–2 on Performance XLA and compiled Crank. One cold step per case. For independent timing, run the same [preset](presets/model-correctness.json) with `suite --purpose performance --capture-mode benchmark --warmup 0 --steps 1 --no-patches` and each stage's settings and worker cap. Include strict mismatches in measurements and exclude them from rankings. |
| [Aligned layout recovery](campaigns/aligned-layout-recovery.json) | Standard-build checks for both AlexNet inference crashes, three level 2 CNN readback failures and a passing Tiny MLP control. See [the aligned matrix](../docs/model-correctness.md). |
| Model correctness · [aligned XLA](campaigns/model-correctness-xla.json) and [Crank](campaigns/model-correctness-crank.json) | One cold BF16 step per [workload and mode](presets/model-correctness.json), seed 7, no timing or NoC. XLA fills 46 default-size cells plus three ResNet-18 size checks; supply level 2 Transformer and ViT training from the [reader checks](../docs/operator-results.md#sharded-matmul-readers) and level 1 ResNet-18 32×32 training from `702d8467`. Crank runs all 16 cells compiled at level 0. |
| [ResNet-18 SDPA checks](campaigns/resnet18-sdpa.json) and [Focus SDPA](campaigns/focus-xla-sdpa.json) | Standard build vs fusion at shared HiFi4/FP32. Both include [attention precision propagation](../patches/fixes/sdpa-config/README.md). |
| [ResNet-18 fusion checks](campaigns/resnet18-fusion.json) and [Focus fusion](campaigns/focus-xla-fusion.json) | Standard build, [matmul and attention patches](../patches/performance/README.md#activation-and-attention-fusion), then binary activation fusion on the same isolated build. Check ResNet-18 first. |
| [Focus shared settings](campaigns/focus-xla-verification.json) | One worker, full traces. Compare level 0, level 1 and level 1 with device-resident constant inputs across the same three models in inference and training. |
| [Focus training levels](campaigns/focus-training-levels.json) | Three measured steps per model at TT-XLA levels 0, 1 and 2. Fixed Performance executor, BF16, HiFi4 and FP32 accumulation, with device timing only. |
| Focus native options · [training](campaigns/focus-xla-training.json) and [inference](campaigns/focus-xla-inference.json) | TT-XLA at fixed precision. Training uses independent suites with a level 1 control. Inference screens compiler options, execution paths and image layouts, then confirms the level 0 reference and native shortlist with NoC. |
| [Focus training executors](campaigns/focus-training-executors.json) | TT-XLA metadata vs default execution. Compare backward graph outputs, dispatches, device span and gradients. The default path loses source markers. |
| [Aligned TT-XLA BatchNorm](campaigns/alignment-xla.json) | One native backward step against [eager CPU statistics and gradients](../docs/stack-alignment.md#matched-validation). |
| [Aligned singleton mean](campaigns/alignment-mean.json) | Check the final ResNet-18 BatchNorm at 1×1 and an unaffected 2×2. See [pre-existing input-gradient errors](../docs/operator-results.md#aligned-singleton-batchnorm). |
| [Aligned TT-XLA layers](campaigns/alignment-layers.json) | Four [native layer checks](../models/README.md#layer-diagnostics) on the aligned standard build. |
| [Aligned layer costs](campaigns/alignment-costs.json) | Time the same four layers. The separate [block preset](presets/alignment-block.json) checks the standard residual block without timing. |
| [Aligned projection costs](campaigns/alignment-projection-costs.json) | Measure the standard 4×4 projection after [cold checks](presets/alignment-convolution.json). |
| [ResNet-18 inference](campaigns/resnet18-campaign.json) | Standard build, executor, fidelity, input layout, compiler and convolution settings. The 64×64 searches require `infer-64--native`; the 224×224 spatial search requires an eligible level 2 result. Verify finalists with one worker. |
| [JIT cache](campaigns/jit-cache-validation.json) | Temporary vs stable paths, cold vs warm caches and concurrency. Compare JIT hits, RSS, capture time and device cycles separately. |
| [Residual guard](campaigns/residual-guard-validation.json) | Nine standard-build ResNet-18 inference cases. Check the 32×32 level 2 shard regression and both final residual adds. |
| [Residual guard coverage](campaigns/residual-guard-coverage.json) | Additional standard-build CNN inference and native backward cases. Count the shared 64×64 inference case once. |
| [Layout safety](campaigns/layout-safety-validation.json) | Standard-build CNN checks; [historical comparisons](../patches/fixes/layout-safety.md). |
| [Shard costs](campaigns/shard-costs.json) | Compare standard levels 1 and 2 on the [affected workloads](presets/shard-costs.json), with one Tiny MLP level 2 control. See [historical isolated costs](../docs/operator-results.md#shard-fix-device-costs). |
| [CNN correctness](campaigns/cnn-correctness.json) | Standard CNN workloads. Use [quick checks](#quick-correctness-checks) for iteration. |
| [ReLU diagnostics](campaigns/relu-diagnostics.json) | Compare standard-build [activation masks and local gradients](../docs/campaigns.md#relu-probes) without device timing. |
| [Large filter](campaigns/large-filter-validation.json) | Standard training and inference checks. [AlexNet backward](../docs/operator-results.md#sliced-convolution-verification) completes with remaining strict gradient failures. |
| [Reduction shards](campaigns/reduction-shards-validation.json) | One untimed native step on the isolated AlexNet classifier with standard TT-Metal 07. |
| [Training forward](campaigns/training-forward-validation.json) | `standard` → `precise` adds optional arithmetic with BF16 rounding preserved in both builds. Probes only. |
| [Native gradients](campaigns/native-gradient-validation.json) | ResNet-18 `standard` → `forward` → combined `ordered`, with timing and no probes. AlexNet requires the retired filter workaround. |

## Suite presets

For individual experiments, pass a JSON file to `tt-profile suite --purpose experiment --config`. Campaigns reference these paths relative to the campaign file.

- [TT-Crank lowerings](presets/crank-lowerings.json): one compiled level 0 backward step per [original blocker](../docs/crank.md#compiled-operator-checks) with the standard fixes.
- [TT-Crank levels](presets/crank-levels.json): matched Tiny MLP native training at levels 0–2 on one build. See [level verification](../docs/optimisations.md#native-crank-optimisation-levels).
- [Crank level 2 regressions](presets/crank-level2-regressions.json): isolated upsampling, encoder-decoder backward and an unaffected MLP control. See [standard fix verification](../docs/crank.md#level-2-scatter-and-compiler-queries).
- ResNet-18: [inference](presets/resnet18-inference.json), [native backward](presets/resnet18-native.json), [precision](presets/resnet18-precision.json), [compiler options](presets/resnet18-options.json), [cache peers](presets/resnet18-cache-peers.json).
- CNN validation: [residual guard](presets/residual-guard-workloads.json), [aligned ResNet-18 and AlexNet input filters](presets/aligned-input-filters.json), [filter gradients](presets/large-filter-workloads.json), [training forward](presets/training-forward-workloads.json).
- Standard layout checks: [AlexNet inference](presets/matmul-tiles.json) and [Residual CNN backward](presets/sharded-readback.json) use `--no-patches`. The [grid check](../patches/archive/fixes/shard-grid/README.md) covers mock grids and the isolated stride-2 convolution.

The [archive](archive/README.md) preserves the original scripts and estimates.
