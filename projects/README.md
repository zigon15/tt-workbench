# Projects

Start with the [workspace setup](../README.md#quick-start) on Linux x86-64.

## Profiler

[tt-profile](profiler/) runs a [PyTorch model](../models/README.md) on CPU or [Blackhole TT-Sim](../docs/setup.md). It records calls, [checks tensors](../docs/campaigns.md#numerical-checks) against eager CPU execution and saves traces in the [selected run store](../docs/setup.md#checkout-and-output).

```bash
uv run tt-profile run tiny_cnn --purpose diagnostic --backend cpu
```

## Trace Explorer

[tt-explorer-ui](trace-explorer/) reads saved runs offline, connects [PyTorch layers to device kernels](../docs/images/operation-path.png) and models network routes from full simulator traces. New captures require the profiler in the same environment.

The Runs page shows the latest [standalone regression](../patches/README.md#standalone-regressions) results by scope for the selected suite. Retrying operator tests preserves compiler and host results. The source tooltip lists checks and report paths. Model results and rankings remain independent.

**Chip / NoC** steps through individual transfers, groups commands by flow or plays windows of recorded issue ticks. Map settings control hover direction, depth, progressive expansion and optional tooltips per pane. Pin a link to see the bytes, tick span and assumed capacity behind its estimated demand. Hovering a multicast receiver highlights its branch. Following connections across several transfers suggests possible paths; it cannot prove data dependencies. See [NoC measurement limits](../docs/campaigns.md#measurement-limits).

**Chip / NoC → TT-NPE** switches the chip pane to simulated playback. [Install the optional estimator](../docs/setup.md#optional-tt-npe) to simulate, or load cached timelines with `zstd`. **Step** joins the visible dispatches. **Simulate** starts playback at cycle zero with Loop on by default. **Load cache** opens paused. **Liquid flow** shows [resident data](../docs/campaigns.md#data-residency) and byte-scaled transfers. L1 Auto scales all cores to the largest per-core fill in the selection. Use the gear to adjust the L1 and GDDR scales. GDDR reservoirs remain visible on older captures; dashed rims indicate unavailable reservations. **Link demand** shows each timestep directly. Pin a core, DRAM channel or link to follow its traffic. Performance exports include [simulation data and pane filters](../docs/campaigns.md#tt-npe-timelines).

**Chip / NoC → Memory** overlays tracked L1 reservations on cores and one reservoir per DRAM channel at the edges. It works with recorded commands and TT-NPE. Capture with the [optional TT-Metal instrumentation](../patches/candidates/memory-occupancy/README.md). `tt-profile memory ID` and performance exports use the same [dispatch samples](../docs/campaigns.md#dispatch-memory). `tt-profile memory ID --events` reports address and circular buffer coverage for [residency captures](../patches/candidates/data-residency/README.md).

TT-Sim supports [TT-XLA and TT-Crank on one backend](../docs/stack-alignment.md). Suites use one frontend. The patch picker uses the [CLI compatibility rules](../patches/README.md#frontend-compatibility). Switching frontends keeps checked sets visible and validation reports incompatible choices. Full has separate XLA and Crank patch tabs. Trace Explorer groups [standard fixes](../patches/fixes/README.md) by name and shows the selected repository patches for each fix. TT-Crank suites can select [isolated candidate fixes](../docs/crank.md#candidate-fixes) and [optimisation levels](../docs/crank.md#choose-execution) for regional and compiled graphs.

**Runs → Captured data** shows availability for the current model, including archived captures. ✓ means available, ◐ partial or uncertain, ✕ missing and — inapplicable. Hover for coverage. Device timing and core activity use measured calls; NoC and check summaries include warm-up when recorded. The Checks column reports numerical outcomes separately.

**Memory allocations** checks for Tracy allocation lifetimes. **Memory occupancy** checks for L1 and GDDR samples at each dispatch. **Data residency** shows transfer address coverage and circular buffer reserve, push and pop counts. A tick requires records for every dispatch, both addresses on every payload transfer and all three buffer event types somewhere in the capture. Older traces show an ellipsis during the background check. See [residency limits](../docs/campaigns.md#data-residency).

**Runs** opens on **Performance** and remembers your selection. Verification contains correctness checks, Experiments contains trials and Diagnostics contains probes and debugging runs. **All runs** includes Unclassified. Opening a capture from a different category reveals it temporarily. Filter by model or search by commit. **Review → Review history…** previews inferred labels for old captures. **Review storage…** shows capture sizes, possible replacements and reasons to keep each attempt. Select one or more runs and use **Classify history** to correct a label or restore Automatic. See [history categories](../docs/campaigns.md#history-categories) and [cleanup previews](../docs/campaigns.md#history-retention).

The [grouped chart](../docs/campaigns.md#measurement-limits) highlights the selected Workbench revision. The Performance table shows the selected model's median, range and percentage changes against the previous comparable commit and the selected baseline. Click a repeated point (×N) to choose a capture. Individual mode separates repeats. JSON and CSV include all metrics for the filtered history, including hidden series.

**Runs → Benchmarks** previews and launches [benchmark tiers](../benchmarks/README.md#benchmark-tiers) and custom campaigns. Full can run either frontend independently or both. Choose a Git revision or saved snapshot. Select the experiments store to freeze local edits. Capture configuration tooltips include snapshot, image and build IDs. Review the [pinned preview](../docs/campaigns.md#isolated-execution) before launch. The [shared worker queue](../docs/campaigns.md#overlapping-captures) and separate report worker are optional for independent TT-XLA stages. **Preview cache** shows [compiler retention](../docs/setup.md#compiler-cache-retention) eligibility and protection reasons for the selected store. **Compare** accepts a completed benchmark of the same tier with a shared frontend as a baseline. The [TT-XLA execution mode](../benchmarks/README.md#benchmark-tiers) is on the Workloads tab for benchmarks and the Compiler tab for custom profiles. Custom TT-XLA profiles start in Diagnostics for source links and ReLU probes. Compiled TT-Crank training supports [ReLU](../docs/campaigns.md#relu-probes) and [BatchNorm](../docs/campaigns.md#batchnorm-probes) probes under **Checks & runtime**. In **Checks**, `local:` rows compare BatchNorm with CPU on the device's layer inputs and incoming gradients. For [quick CNN checks](../benchmarks/README.md#quick-correctness-checks), load `benchmarks/presets/cnn-quick.json` or select an individual [layer](../models/README.md#layer-diagnostics) in the model list. The eager Crank operation path groups dispatches by ATen call when source markers are available. JSON and CSV exports include these calls. **Checks** shows [forward cosine similarity](../docs/campaigns.md#numerical-checks) and [elementwise failure changes](../docs/campaigns.md#elementwise-failure-changes) from saved comparisons, including for filtered passes and their exports.

```bash
uv run tt-explorer-ui
```

JSON and CSV exports include hidden chart series for the selected calls. See [measurement limits](../docs/campaigns.md#measurement-limits).
