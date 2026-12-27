# Benchmarks

Use `tt-profile` to compare compiler settings and check correctness on
simulated Blackhole hardware. Each [suite preset](presets/) selects
[models](../models/README.md) by `experiment` ID and defines the inputs,
compiler settings and capture options. A [campaign](campaigns/) runs a
sequence of suites. Its `config` paths are relative to the campaign file,
for example `../presets/resnet18-inference.json`.

Run `uv sync --locked` from the repository root. Validation previews the
stages without starting captures. To run them, install the
[simulator stack](../docs/reference.md#blackhole-simulator-and-tt-xla)
and start from a clean checkout. Workbench saves traces and reports in
`output/runs/`. The [archive](archive/README.md) preserves earlier scripts
and estimates.

## Capture and compare

The [ResNet-18 campaign](campaigns/resnet18-campaign.json) screens compiler
settings, precision, input layouts, convolution and sharding options. It
captures full traces for the shortlisted variants.

```bash
uv run tt-profile campaign validate benchmarks/campaigns/resnet18-campaign.json
```

The 64×64 follow-ups require the CPU-constant native trial to qualify.
The spatial search selects the fastest qualifying 224×224 level 2 trial.
Check the [campaign guide](../docs/campaigns.md) before running; final matched
one-worker verification remains separate.

For matched patch experiments, the [inference preset](presets/resnet18-inference.json)
uses 32, 64 and 224 pixel inputs at level 2. The [native backward preset](presets/resnet18-native.json)
captures one cold 64×64 training step at level 0 to diagnose gradient costs.
Both use BF16, HiFi4, FP32 accumulation, seed 7, NoC capture and one worker.

```bash
uv run tt-profile suite --config benchmarks/presets/resnet18-inference.json --no-patches
uv run tt-profile suite --config output/runs/suites/BASELINE_ID/configuration.json \
  --baseline BASELINE_ID --patch p2-bn-fold --name p2
uv run tt-explorer-ui CANDIDATE_ID --export output/p2.zip
```

Use a separate suite per candidate. Repeat `--patch` to test combinations.
See the [patch descriptions](../patches/performance/README.md) for scope.

The two screening presets run 64×64 BF16 inference with one warm-up and one
measured step. The [precision preset](presets/resnet18-precision.json) varies
optimization level, math fidelity and FP32 accumulation. The [compiler preset](presets/resnet18-options.json)
changes one setting at a time. Run suites separately because the TT stack
is locked during capture.

```bash
uv run tt-profile suite --config benchmarks/presets/resnet18-precision.json
uv run tt-profile suite --config benchmarks/presets/resnet18-options.json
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

The [JIT campaign](campaigns/jit-cache-validation.json) compares repeated
64×64 screens with temporary and stable paths, with verbose diagnostics in a
separate stage. A full trace primes a second cache before running the
[same six trials](presets/resnet18-cache-peers.json) with one, three and six
requested workers. Use `uv run tt-profile compilation ID --json` to inspect
timings, RSS, reservations and hit counts. Check CPU agreement, device timing
coverage and cycle variation across stages.

## Validate the residual guard

The [ResNet-18 validation campaign](campaigns/residual-guard-validation.json) isolates
the TT-MLIR guard. Both builds use the same 32, 64 and 224 pixel inputs,
native folding at levels 1 and 2, and a level 2 control without folding.
These are fixed correctness cases. Run all nine directly on each build
with full tracing, six requested workers, one warm-up and three measured
steps. The standard 32×32 level 2 folding case should reproduce the shard
error. Check all 18 outcomes, including failures, before expanding coverage.

```bash
uv run tt-profile campaign validate benchmarks/campaigns/residual-guard-validation.json
uv run tt-profile campaign run benchmarks/campaigns/residual-guard-validation.json --background
uv run tt-profile leaderboard --campaign ID --include-excluded
uv run tt-profile analyse RUN_ID --module layer4.0.downsample.0
```

Check matching model and fixture hashes, patch identities, CPU BF16 agreement,
fallbacks and timing coverage. Inspect both final residual additions in the
TTNN graph. A passing candidate where the standard build failed establishes
compatibility; compute timing changes only for passing pairs.

After ResNet-18 validation and approval, validate and run the
[broader campaign](campaigns/residual-guard-coverage.json) with the same commands.
Count the first campaign's `infer-64--native` pair once. Each build adds
[four CNN inference and five native backward captures](presets/residual-guard-workloads.json)
in one six-slot pool.
AlexNet and ResNet-18 training each run alone. Check all 36 results across
both campaigns, including gradient quality even when both builds fail.
Campaign completion alone does not establish eligibility for promotion.
The isolated convolution cases are in the
[compiler regression](../patches/candidates/residual-guard/tt-mlir/02-test-dynamic-residuals.patch).

## Reproduce layout failures

The [layout safety campaign](campaigns/layout-safety-validation.json) combines
the residual guard and layout fixes. It runs ResNet-18 first, then five
affected CNN cases. See the [candidate guide](../patches/candidates/layout-safety/README.md)
for the failure mechanisms, validation commands and outstanding issues.

The [ReLU diagnostic campaign](campaigns/relu-diagnostics.json) uses the same
candidate pair and seed with [activation and gradient probes](../docs/profile-capture.md#trace-relu-gradients).
It starts with the ResNet-18 inference check and native training, then probes
the three small CNNs. Device timing and NoC collection are disabled. Inspect
`uv run tt-profile analyse RUN_ID --probes` even when the strict checks fail.

The [large filter campaign](campaigns/large-filter-validation.json) repeats
one [preset](presets/large-filter-workloads.json) on the standard build,
the combined layout candidates and those candidates with the
[filter-gradient fix](../patches/candidates/large-filter-gradient/README.md).
It checks ResNet-18 first and runs AlexNet on the same build. Both native
training profiles use a larger profiler buffer to investigate lost markers.

The [training forward campaign](campaigns/training-forward-validation.json)
compares the standard build, the layout candidates, the separate
[BF16 cast guard](../patches/candidates/bf16-roundtrip/README.md) and
the optional [precision patch](../patches/precision/training-forward/README.md).
It probes native backward with BF16 inputs, one worker and no timing.

The [reduction shard campaign](campaigns/reduction-shards-validation.json)
checks [AlexNet bias gradients](../patches/candidates/reduction-shards/README.md)
and device timing without detailed NoC on the large filter workloads.
The [native gradient campaign](campaigns/native-gradient-validation.json)
includes those same three stages. Compare `shards` with `roundtrip` for the
cast guard, `roundtrip` with `forward` for ResNet-18 forward precision and
`forward` with `ordered` for the additional ResNet-18 gradient changes.
Run it once for both investigations.
