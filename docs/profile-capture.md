# Capture and export a model profile

If you already have a run ID or directory, skip to [Export a saved run](#export-a-saved-run).
If you have a ZIP, start with [profile analysis](profile-analysis.md).

## Choose a workload

Run from the repository root on Linux x86-64. Install `uv` and run
`uv sync --locked` for the Python 3.12 workspace. CPU captures need no simulator.
For TT-Sim, follow the [Blackhole setup](reference.md#blackhole-simulator-and-tt-xla)
and verify it with `uv run tt-profile smoke`.

| Experiment | `--size` (first is default) | Mode |
|---|---|---|
| `tiny_cnn` | 8, 16, 32 | Native backward by default; `--backward matmul` also available |
| `tiny_mlp` | 128, 32, 64 features | Two linear layers with a hidden width of twice the input |
| `alexnet` | 224 | Full classifier with dropout omitted for repeatable checks |
| `resnet18` | 32, 64, 224 | Native backward by default; training uses two images |
| `residual_cnn` | 16, 8, 32 | Two padded convolutions with a skip connection |
| `encoder_decoder_cnn` | 32, 16, 64 | RGB downsampling, nearest-neighbour upsampling and reconstruction |
| `simple_transformer` | 64, 32, 128 features per token | One pre-norm encoder block with two attention heads over 32 tokens |
| `vit` | 32 | RGB classifier with 4×4 patch embeddings, two encoder blocks, mean pooling and ten logits |

Both transformers use learned positions, explicit self-attention and a GELU
feed-forward network without dropout. The key projection omits its bias:
it would add the same constant to each score in a softmax row. The simple
encoder consumes continuous token features and returns one vector per token.

For inference on any model, select **Inference only** or pass `--forward-only`.

The [registry](../experiments/src/tt_experiments/__init__.py) also retains
`single_conv` for individual CLI tests and old captures.
Training steps reuse the same inputs, weights and output gradient, clearing
gradients each step. There is no optimizer update.

## Profile a suite

Start from a clean Workbench checkout. TT-Sim also checks the local TT-XLA,
TT-MLIR, TT-Metal and TT-Sim repositories, including submodules. Uncommitted
changes require **Allow dirty working trees for this run** or `--allow-dirty`.
This consent is never loaded from a preset. Review `patches/` before sharing:
the recorded tracked diff can include private edits. Untracked contents are
fingerprinted; keep them separately to reproduce the run.

```bash
uv run tt-profile suite --models tiny_cnn tiny_mlp residual_cnn \
  --backend ttsim --forward-only --noc --warmup 1 --steps 3 --workers 2
uv run tt-profile suite --config output/runs/suites/SUITE_ID/configuration.json
uv run tt-profile suite --retry SUITE_ID
uv run tt-explorer-ui SUITE_ID --export output/suite.zip
```

Replace `SUITE_ID` with the printed directory name. In **New run**, enable
**Select multiple models** and choose input size, passes and measured steps
for each model. Compiler settings, seed, precision and instrumentation are shared.
**Save preset** writes a version 1 suite with a `profiles` array of individual
presets. Choose **Compare against** to remember a baseline. Selecting one
model for a new run makes a single capture. Reopening an existing suite
preserves its suite identity and any per-model overrides. The editor lists
fields that differ; changing a shared field applies its new value to the selection.

Each simulator runs in its own process with its own Tracy connection, temporary
files and compilation cache slot. **Auto** limits concurrency to two workers.
The scheduler also uses a memory budget and can serialize large models.
Set `--workers 1` for comparable host timings. A failure normally leaves other
models running. `--fail-fast` skips queued models after the first unsuccessful
result. Cancel one model in the queue or cancel the whole suite. **Retry
unfinished** creates a fresh suite for failed, mismatched or interrupted work.

Under `output/runs/suites/<suite-id>/`, `suite.json` tracks progress,
`configuration.json` holds the resolved workload, including queued models, and
`models/<experiment>/manifest.json` holds each capture's results and provenance.
Use `SUITE_ID:tiny_cnn` as a model capture ID. The suite records shared provenance
in `suite.json`; `build.json` records TT build inputs and binary hashes.
Scripts reading older suites should use `suite.json` → `models` for statuses
and each model manifest for benchmarks. New captures omit the redundant
`results.json` and `provenance.json` files.
If source state changes during capture, the results are flagged and excluded
from regression decisions.

## Capture from Trace Explorer

From the workspace root, run `uv run tt-explorer-ui`. Choose **New run** or **File → New profile**
(Ctrl+N), even with no saved runs. New profiles start with **TT-Sim** and
**Capture NoC traffic** on. Select **CPU** for a local run without the simulator.
Choose a model and either generate an eager CPU reference in this run or reuse
a completed CPU capture.
The latter fixes the fixture, seed, shape and training/inference mode.
Select **Compiler** for TT options and **Checks & runtime** for tolerances,
the worker timeout and NoC buffer size.

In **New profile** and **Duplicate and edit**, hover over **Backward path**
to see which gradients `matmul` rewrites and when it can bypass a TT-Sim
kernel limitation. Other tooltips explain compiler trade-offs, disabled
settings and how the profiler checks numerical errors.

**Compiler default** omits the override;
**Off** explicitly disables an option. Use **Reset** beside an edited setting
or **Reset compiler settings** to restore all compiler defaults and the
metadata execution path. Both keep your workload and numerical limits intact.

**Save preset** and **Load preset** use versioned JSON. To reuse the same choices
in a terminal, pass the saved file to `tt-profile run --config` or
`tt-profile suite --config`. **Run profile** closes the current
trace and opens a capture screen. The previous run remains on disk. The bar
at the top animates during startup and the first pass, which can include
compilation. It then counts completed passes. Training has two passes per
step and inference has one.

Live worker and Tracy logs fill the rest of the window. Turn off **Auto-scroll**
to read earlier lines. **Copy** copies the selection or the displayed log.
**Clear** only clears the display. The viewer keeps the latest 5,000 lines
and may skip large bursts. Full logs remain in the run's `logs/` folder.
**Cancel capture** stops the worker. After cancellation or execution failure,
the logs stay visible. Choose **Open partial trace** if a run was saved, or
**File → Saved runs** to return to an earlier capture.

Completion opens the captured run. Numerical mismatches also open **Checks**.
The status beside the backend and precision describes the open run. Green means all tensor
checks passed, amber means at least one failed, red means execution failed,
and gray means cancellation or no checks. Hover for the first mismatch or
failure reason. Click the status to open **Checks**.
The **File** menu offers
**View configuration**, **Run again**, **Duplicate and edit** and
**Compare with…**. **Run again** submits the saved settings directly.
**Duplicate and edit** opens the editor. Both use the currently installed model
code and runtime.

Captures require `tt-profiler` in the viewer's Python environment. The standalone
viewer supports offline viewing, export and comparison. Opening the editor
loads static options; source and build checks begin when you submit. If the
checkout is dirty, you can approve saving local changes for this run only.
`--output DIR` selects the run store for both browsing and new captures.

## Reuse a preset in the CLI

Pass `manifest.json` directly to `--config` or use **Save preset** in the editor.
Version 2 manifests store resolved settings once, with `warmup_steps`, `measured_steps`
and `total_steps`. The preset and CLI still use `steps` for measured steps and
`warmup` for extra steps. Version 1 manifests and presets remain readable.
Remove `tt_python` from older presets to use the local source build.
Reference paths may need updating after a move.

```bash
uv run tt-profile run --config /path/to/run/manifest.json --steps 3
uv run tt-profile run single_conv --backend ttsim --forward-only --steps 1 \
  --optimization-level 0 --math-fidelity hifi4 --no-fx-fusion
```

Explicit flags override preset fields. A minimal preset is
`{"version":1,"experiment":"single_conv","backend":"cpu","steps":1}`.
Use underscore keys for hyphenated flags and `"backward":"none"` for
inference. Omit `seed` and `size` when supplying `reference`.
See [compiler settings](reference.md#compiler-settings) for the available controls.

On the pinned Blackhole stack, levels 1 and 2 use a compiler mock board.
Its default 12-column grid conflicts with the simulator's 13-column system
descriptor. For the verified source files and simulator pair the profiler gives the
compiler a private copy of `blackhole_P150.yaml` with one column harvested.
The simulator, installed files and level 0 are unchanged. The run records
`op_model` in the manifest and the descriptor under `inputs/`. Other builds
with different descriptor hashes keep their own descriptors.

## Capture a reproducible pair

First generate a CPU reference. Each invocation prints `Run:` followed by a
unique directory under `output/runs/single/`. Replace `CPU_RUN_ID` and
`TT_RUN_ID` below with the corresponding directory basenames or full paths.
Use explicit IDs when multiple agents are capturing runs.

```bash
uv run tt-profile run tiny_cnn --backend cpu --seed 7 --size 8 --steps 2
uv run tt-profile run tiny_cnn --backend ttsim --reference CPU_RUN_ID \
  --steps 2 --backward matmul --noc
```

`--reference` reuses the fixture, seed and size and defaults to the reference
step count. Omit `--seed` and `--size` on that command. Match the step count
and training/inference mode for comparisons. The CPU defaults to FP32 and
TT-Sim to BF16. Each capture computes its eager CPU reference at the selected
precision. **Checks** shows the precision used for the reference.
`--noc` records transfers and core activity and adds instrumentation overhead.
Keep this setting consistent across performance comparisons.

The example uses `--backward matmul` for the supported 1×1 convolution
gradients because native backward can fail on the pinned stack. Record the
choice: it changes the work being measured. See [backward paths and numerical
gates](reference.md#backward-path-and-numerical-gates).

For ResNet-18 inference, use the CPU ID from this pair:

```bash
uv run tt-profile run resnet18 --backend cpu --size 32 --steps 1 --forward-only
uv run tt-profile run resnet18 --backend ttsim --reference CPU_RUN_ID --steps 1 --noc
```

For a ResNet-18 training capture, keep **Native** under **Backward path** or run:

```bash
uv run tt-profile run resnet18 --backend cpu --steps 1
```

Training uses two images so BatchNorm has two samples per channel at the
smallest feature maps. Inference keeps a batch of one. A CPU reference
selects the matching mode automatically. The `matmul` rewrite only supports
the smaller CNN fixtures. Native ResNet-18 backward on TT-Sim is experimental.
On the pinned stack, a 32×32 BF16 run exceeded the logit error limits and
stopped during backward at a reader buffer limit (136 bytes vs 128).
New TT-Sim ResNet-18 training profiles allow 3,600
seconds for all steps. Explicit timeouts, including saved presets, take precedence.

## Check the capture

Read `manifest.json` and `reports/summary.md` in the printed directory.
For `tt-profile run`, exit **0** means the checks passed, **1** indicates an
execution failure or missing events, and **2** means a numerical mismatch.
The TinyCNN BF16 example can exit 2. Preserve the run for diagnosis and
report the failed checks before drawing performance conclusions.

For `--noc` on the pinned Blackhole simulator and compatible source build, the profiler
uses a private `inputs/brisc.cc` and a separate TT-Metal cache. The firmware
signals host completion after flushing the profiler buffers. Earlier captures
could lose traffic or stop with `noc_at_len_be=0` if the host reset those
buffers during a write. Recapture affected runs to recover complete records.
Check `manifest.json` → `noc_firmware` for the original and patched hashes.
Other firmware hashes keep their original implementation. Unset
`TT_METAL_RUNTIME_ROOT` and `TT_PJRT_PLUGIN_DIR` for managed captures.

- Inspect `logs/worker.log` for execution errors and `logs/tracy.log` for
  missing device records. See the [run directory layout](reference.md#experiment-outputs).
- `uv run tt-profile compare CPU_RUN_ID TT_RUN_ID` checks tensor agreement.
- `uv run tt-profile replay TT_RUN_ID` rebuilds the saved profiler reports
  offline. Export directly when the saved run should remain unchanged.

## Export a saved run

```bash
uv run tt-explorer-ui TT_RUN_ID --export output/baseline.zip
uv run tt-explorer-ui TT_RUN_ID --step 1 --phase backward --module conv1 \
  --export output/conv1-backward.zip
```

The first command exports the entire run without a display. The second
selects TinyCNN's `conv1` backward calls in the second step (steps start at
zero). CPU runs use the same exporter. Choose a different filename for each
candidate: an existing ZIP at the destination is replaced.

On a desktop, `uv run tt-explorer-ui TT_RUN_ID --view performance` opens
the sortable groups. **Export** offers the whole run or the current filters,
including search. **Ctrl+E** exports the filtered calls from any view.
See [profile analysis](profile-analysis.md) for file formats and metric definitions.
