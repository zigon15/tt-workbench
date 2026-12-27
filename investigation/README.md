# ResNet-18 Hardware Lowering Investigation

Compare ResNet-18 compiler settings on simulated Blackhole hardware. The two
screening presets run 64×64 BF16 inference with device timing, one warm-up step and
one measured step, requesting up to six workers. **Precision** varies optimization level, math fidelity and
FP32 accumulation. **Compiler controls** changes one setting at a time from
level 2 with HiFi4 and FP32 accumulation.

## Capture and compare

The [campaign](resnet18-campaign.json) combines the stock, executor, precision,
input, combined, convolution and spatial searches with full-trace shortlists.
Validate without starting captures:

```bash
uv run tt-profile campaign validate investigation/resnet18-campaign.json
```

The 64×64 follow-ups require the CPU-constant native trial to qualify.
The spatial search selects the fastest qualifying 224×224 level 2 trial.
Check the [campaign guide](../docs/campaigns.md) before running; final matched
one-worker verification remains separate.

For matched patch experiments use `resnet18-inference.json` (32, 64 and 224
pixels at level 2) or `resnet18-native.json` (one cold 64×64 training step at
level 0, matching the compiler pipeline where the gradient cost was observed).
Both fix BF16, HiFi4, FP32 accumulation, seed 7, NoC capture and one worker.
Training is a diagnostic: compare the same step and check gradient agreement.

```bash
uv run tt-profile suite --config investigation/resnet18-inference.json --no-patches
uv run tt-profile suite --config output/runs/suites/BASELINE_ID/configuration.json \
  --baseline BASELINE_ID --patch p2-bn-fold --name p2
uv run tt-explorer-ui CANDIDATE_ID --export output/p2.zip
```

Use a separate suite per candidate. Repeat `--patch` to test combinations.
See the [patch descriptions](../patches/performance/README.md) for scope.

From the repository root, install the [simulator stack](../docs/reference.md#blackhole-simulator-and-tt-xla)
and run `uv sync --locked`. Run suites separately because the TT stack is locked during capture.

```bash
uv run tt-profile suite --config investigation/resnet18-precision.json
uv run tt-profile suite --config investigation/resnet18-options.json
uv run tt-profile suite --confirm SUITE_ID
uv run tt-explorer-ui SUITE_ID --export output/resnet18-history.zip
```

Confirmation repeats passing candidates with full NoC traces and up to six
workers. Add `--workers 1` for final reference verification.
Use `--size 32` or `--size 224` to change resolution. Use `--backward native --workers 1`
for training; check free disk space first. A two-step 32×32 training capture
with NoC tracing used about 12 GiB. In **Runs**, right-click a model and choose
**Compare with variant**. Check numerical results, source changes, kernel
settings and timing coverage before comparing cycles.

## Validate kernel reuse and concurrency

Run `uv run tt-profile campaign validate investigation/jit-cache-validation.json`,
then `uv run tt-profile campaign run investigation/jit-cache-validation.json --background`.
Inspect `uv run tt-profile compilation ID --json`. This uses new cache directories
per campaign. Compare repeated 64×64 screens with temporary and stable paths.
The verbose diagnostic is separate. A full trace primes a second namespace
before six identical trials at each concurrency. Compare stage elapsed time,
CPU checks, device coverage, cycle variation, RSS and hit counts.

## Validate the residual guard

The [ResNet-18 validation campaign](residual-guard-validation.json) isolates
the TT-MLIR guard. Both builds use the same 32, 64 and 224 pixel inputs,
native folding at levels 1 and 2, and a level 2 control without folding.
These are fixed correctness cases. Run all nine directly on each build
with full tracing, six requested workers, one warm-up and three measured
steps. The standard 32×32 level 2 folding case should reproduce the shard
error. Check all 18 outcomes, including failures, before expanding coverage.

```bash
uv run tt-profile campaign validate investigation/residual-guard-validation.json
uv run tt-profile campaign run investigation/residual-guard-validation.json --background
uv run tt-profile leaderboard --campaign ID --include-excluded
uv run tt-profile analyse RUN_ID --module layer4.0.downsample.0
```

Check matching model and fixture hashes, patch identities, CPU BF16 agreement,
fallbacks and timing coverage. Inspect both final residual additions in the
TTNN graph. A passing candidate where the standard build failed establishes
compatibility; compute timing changes only for passing pairs.

After ResNet-18 validation and approval, validate and run the
[broader campaign](residual-guard-coverage.json) with the same commands.
Count the first campaign's `infer-64--native` pair once. Each build adds
four CNN inference and five native backward captures in one six-slot pool.
AlexNet and ResNet-18 training each run alone. Check all 36 results across
both campaigns, including gradient quality even when both builds fail.
Campaign completion alone does not establish eligibility for promotion.
The isolated convolution cases are in the
[compiler regression](../patches/performance/p2-residual-guard/tt-mlir/02-test-dynamic-residuals.patch).

## Earlier exploratory work

The original [single captures](../output/investigation/resnet18_runs/) open with
`uv run tt-explorer-ui --output output/investigation/resnet18_runs`. Their
optimized configurations failed numerical checks. The earlier estimate of
75–98% fewer cycles is a projection. The saved `results/measured_runs.csv`
predates the inference captures and lacks valid cycle timings; use the
profiler manifests and Explorer exports for measurements.

The saved sharding estimates are historical snapshots. Running
`simulate_heuristics.py` replaces `conv_heuristics_by_size.csv`,
`heuristic_scope_summary.csv` and `heuristics_simulation.json` with updated
estimates. The current script selects different shard layouts for 53 of
the 120 convolution cases. Check device dispatches for measured layouts.

## What it does

- **`trace_stats.py`** — Parses captured TT-Sim traces (`events.json`, `noc.json`, `profile_log_device.csv`, and `manifest.json`) into per-pass totals, active-core histograms, per-operation cycle shares, and root-cause attribution CSV/JSON tables in `results/`.
- **`simulate_heuristics.py`** — Ports TT-Metal and TT-MLIR lowering heuristics (`determine_conv_config_for_auto_shard`, `determine_parallel_config`, `TilizeWithValPadding` row-block threshold, `FlattenSlidingWindow` NCHW vs NHWC `32×32` tile padding, and `Permute` subtile-padding NoC writes) across all six `(size × mode)` scopes.
- **`capture_ab.py`** — Historical driver for the seven single captures. Use the suite presets for new measurements.
- **`model_proposals.py`** — Evaluates six composable step-fusion and parallelization proposals (`P1`–`P6`) across all six scopes, anchored to measured TT-Sim runs, and writes `results/proposal_waterfalls_all_scopes.csv`.

## How it works

1. Extracts kernel `ZONE_START`/`ZONE_END` spans from TT-Metal device profiler logs and joins them with NoC active-core and payload records.
2. Evaluates TT-Metal's L1-minimizing convolution auto-shard selector and `32×32` tile-padding rules at every ResNet-18 spatial stage (`stem` through `layer4`) for `32×32`, `64×64`, and `224×224`.
3. Models cumulative step and cycle waterfalls as layout ping-pongs (`P1`), BatchNorm decompositions (`P2`), activation epilogues (`P3`), DRAM↔L1 reshards (`P4`), 4D padded weight-gradient permutes (`P5`), and low-core convolutions (`P6`) are combined.

## Recompute the estimates

Run from the repository root after `uv sync --locked`:

```bash
# 1. Simulate C++ lowering heuristics across 32x32, 64x64, and 224x224 (inference & training)
uv run python investigation/simulate_heuristics.py

# 2. Model P1-P6 from the saved inputs and assumptions
uv run python investigation/model_proposals.py
```
