# Capture and export a model profile

If you already have a run ID or directory, skip to [Export a saved run](#export-a-saved-run).
If you have a ZIP, start with [profile analysis](profile-analysis.md).

## Choose a workload

Run from the repository root on Linux x86-64. Install `uv` and run
`uv sync --locked` for the Python 3.12 workspace. CPU captures need no simulator.
For TT-Sim, follow the [Blackhole setup](reference.md#blackhole-simulator-and-binary-tt-xla)
and verify it with `uv run tt-profile smoke`.

| Experiment | `--size` (first is default) | Mode |
|---|---|---|
| `single_conv`, `tiny_cnn` | 8, 16, 32 | Forward and backward by default; `--forward-only` for inference |
| `resnet18` | 32, 64, 224 | Inference only; seeded random weights |

The CLI accepts registered experiments in [`MODELS`](../experiments/src/tt_experiments/__init__.py).
Training steps reuse the same inputs, weights and output gradient, clearing
gradients each step. There is no optimizer update.

## Capture from Trace Explorer

From the workspace root, run `uv run tt-explorer-ui`. Choose **New profile**
(Ctrl+N), even with no saved runs. Select a model, CPU or TT-Sim, and either
generate an eager CPU reference in this run or reuse a completed CPU capture.
The latter fixes the fixture, seed, shape and training/inference mode.
Select **Compiler** for TT options and **Checks & runtime** for tolerances,
the worker timeout, interpreter and NoC buffer size.

**Save preset** and **Load preset** use versioned JSON. **Copy CLI** copies a
shell-quoted command with the same choices. **Run profile** shows the current
phase and elapsed time at the bottom of Trace Explorer, even while you inspect
older runs. The bar animates during startup and the first pass, which can include
compilation. It then counts completed forward and backward passes, not elapsed
time. Training has two passes per step and inference has one. **Logs** shows
worker and Tracy output; **Cancel** stops the worker and retains partial files.

Completion opens the captured run. Green means success, amber indicates a
numerical mismatch and red indicates failure. Check **Checks** for details.
**Dismiss** hides the result. The menu beside **New profile** offers
**View configuration**, **Run again**, **Duplicate and edit** and
**Compare with…**. Reruns use the currently installed model code and runtime.

The viewer requires the profiler in its Python environment or `tt-profile`
on `PATH` for captures. Offline viewing, export and comparison work without it.
`--output DIR` selects the run store for both browsing and new captures.

## Reuse a preset in the CLI

Each new run stores its configuration in `manifest.json` → `profile` and
`inputs/profile.json`. Load only trusted presets: `tt_python` selects an
executable. Paths to a reference or TT interpreter may need updating after a move.

```bash
uv run tt-profile run --config /path/to/run/inputs/profile.json --steps 3
uv run tt-profile run single_conv --backend ttsim --forward-only --steps 1 \
  --optimization-level 0 --math-fidelity hifi4 --no-fx-fusion
```

Explicit flags override preset fields. A minimal preset is
`{"version":1,"experiment":"single_conv","backend":"cpu","steps":1}`.
Use underscore keys for hyphenated flags and `"backward":"none"` for
inference. Omit `seed` and `size` when supplying `reference`.
See [compiler settings](reference.md#compiler-settings) for the available controls.

On the pinned Blackhole wheel, levels 1 and 2 use a compiler mock board.
Its default 12-column grid conflicts with the simulator's 13-column system
descriptor. For the verified wheel and simulator pair the profiler gives the
compiler a private copy of `blackhole_P150.yaml` with one column harvested.
The simulator, installed files and level 0 are unchanged. The run records
`op_model` in the manifest and the descriptor under `inputs/`. Other builds
and explicit runtime root overrides use their own descriptors.

## Capture a reproducible pair

First generate a CPU reference. Each invocation prints `Run:` followed by a
unique directory under `output/runs/<experiment>/`. Replace `CPU_RUN_ID` and
`TT_RUN_ID` below with the corresponding directory basenames or full paths.
Use explicit IDs when multiple agents are capturing runs.

```bash
uv run tt-profile run tiny_cnn --backend cpu --seed 7 --size 8 --steps 2
uv run tt-profile run tiny_cnn --backend ttsim --reference CPU_RUN_ID \
  --steps 2 --backward matmul --noc
```

`--reference` reuses the fixture, seed and size and defaults to the reference
step count. Omit `--seed` and `--size` on that command. Match the step count
and training/inference mode for comparisons. The CPU
defaults to FP32 and TT-Sim to BF16. `--noc` records transfers and core
activity and adds instrumentation overhead. Keep this setting consistent
across performance comparisons.

The example uses `--backward matmul` for the supported 1×1 convolution
gradients because native backward can fail on the pinned stack. Record the
choice: it changes the work being measured. See [backward paths and numerical
gates](reference.md#backward-path-and-numerical-gates).

For ResNet-18, use the CPU ID from this pair:

```bash
uv run tt-profile run resnet18 --backend cpu --size 32 --steps 1
uv run tt-profile run resnet18 --backend ttsim --reference CPU_RUN_ID --steps 1 --noc
```

## Check the capture

Read `manifest.json` and `reports/summary.md` in the printed directory.
For `tt-profile run`, exit **0** means the checks passed, **1** indicates an
execution failure or missing events, and **2** means a numerical mismatch.
The TinyCNN BF16 example can exit 2. Preserve the run for diagnosis and
report the failed checks before drawing performance conclusions.

On the pinned TT-Sim installation, `single_conv --forward-only --steps 1 --noc`
can exit 1 with `noc_at_len_be=0` after producing valid tensors. TT-Sim rejects
a zero-length NoC write. Inspect the partial capture or omit `--noc` to run
inference without transfer instrumentation.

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
