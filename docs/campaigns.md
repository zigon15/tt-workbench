# Benchmark campaigns

A [campaign](../benchmarks/README.md#campaigns) freezes an ordered sequence of suites. Validation projects trial counts; measured results determine which trials advance. Each stage uses one build. Independent TT-XLA stages can share a worker pool.

## Isolated execution

From the [development checkout](setup.md#checkout-and-output), TT jobs, builds, benchmark and campaign launches freeze their sources **before queueing**. Workbench stores a verified ZIP and file manifest under `output/snapshots/`. One locked extraction in `output/.tt-runtime/source/` supplies the host coordinator, reports and read-only Podman source mount. The coordinator uses a separate locked environment under `output/environments/`. Editing or committing in `main/` after freezing is safe. Use trusted sources only: even validation executes the selected revision on the host.

```bash
uv run tt-profile benchmark validate focus --inference-only --revision HEAD
uv run tt-profile snapshot list
uv run tt-profile snapshot verify ID
uv run tt-profile benchmark run focus --inference-only --snapshot ID --background
```

Use clean `HEAD` by default or `--revision REF` to exclude edits. Campaigns and their presets must be inside the snapshot. Interactive JSON on stdin is also supported. `--isolated` still selects snapshot execution explicitly, including for CPU runs. Ordinary CPU profiles stay local; `--local` is available for CPU campaigns and previews.

`--experiment` selects `output/experiments/`, including for unpatched controls. Candidate fixes and dirty TT snapshots select experiments automatically. Use `--experiment --allow-dirty` to freeze working files including staged, unstaged and non-ignored untracked files. Review `git status` first: these archives retain the **actual bytes**. Keep secrets outside the checkout. Dirty compiler repositories remain forbidden. Official benchmarks in `output/runs/` require committed snapshots. Use `--purpose verification` for integration checks and `--investigation NAME` to connect targeted captures.

Explorer, baseline lookup and comparisons read both stores. Duplicate IDs require explicit paths. Use the owning store (`--output PATH`) for management, reruns and campaign status. External stores are independent. Retries and reruns default to the saved snapshot where available. An explicit source selection records a new execution identity.

`workspace status` shows the current extraction. The background coordinator inherits the runtime lock and an archive lease. A separate repository-wide TT lock serialises compiler changes and TT jobs. Resume verifies the local `refs/tt-workbench/campaigns/<ID>` pin and restores the full snapshot. `snapshot show ID` lists references. `snapshot clean --dry-run` previews unreferenced committed previews; `--yes` removes only verified eligible archives. Dirty, referenced and currently extracted snapshots are retained. Cleanup refuses to run with active or queued jobs.

### History categories

New `tt-profile run` and `tt-profile suite` commands require `--purpose`, including presets, screens and confirmations. Use `performance` for timed milestones, `verification` for correctness checks, `experiment` for trials and `diagnostic` for probes. Official benchmark tiers select **Performance** automatically. Custom `--purpose performance` captures default to one timed step without warm-up or NoC. Explicit flags and preset settings take precedence. Use `--capture-mode full` for detailed NoC diagnostics. `--retry` and `--rerun` inherit the original category and reject overrides. Legacy suites without a recorded purpose use the normal selection rules. The saved IDs `benchmark` and `candidate` remain compatible.

Explorer suggests a category as you configure a capture. Timed TT-Sim profiles suggest Performance, untimed checks Verification, trials Experiments and probes or CPU runs Diagnostics. An explicit choice persists until you choose **Use suggestion**. Performance requires timed TT-Sim profiles without diagnostic probes in the official store. Experiment selects the [experiments store](#isolated-execution); `--experiment` alone chooses a store and still requires a purpose for custom captures.

Explorer reads historical tier, patch, instrumentation and timing metadata. Ambiguous runs stay unclassified. `tt-profile history --dry-run` previews the inferred labels in the selected store. `--apply` saves the proposed labels in `history-purpose.json` sidecars. Specify IDs with `--purpose` for corrections or `--automatic` to clear overrides. These actions leave original manifests, snapshots, measurements and numerical eligibility intact.

### History retention

`tt-profile archive --review --dry-run` lists individual captures in the chosen store after seven days by default. Verification needs a newer passing repeat with the same workload, fixture, CPU reference, compiler settings and build. Experiments and diagnostics require review of the investigation. The preview skips Performance history, active and failed runs, controls, pins, referenced baselines and documented evidence. It keeps the newest and fastest matching timed results. Protect any additional IDs with `--keep`. The separate `--superseded` speed rule still applies to unclassified legacy timing comparisons.

Use `tt-profile archive --review --explain` or **Runs → Review → Review storage** for a read-only breakdown by capture and previous attempt, largest first. The report covers catalogued manifests in one store and checks references across both stores. `--json` includes exact IDs and byte counts. **Eligible** counts only review candidates that pass archive preflight. **Inspect** flags cancelled attempts with passing replacements and passing captures in cancelled suites. Verify the replacement, tensors, worker settings and investigation status before considering an exception. **Keep** explains protections; **Unavailable** indicates failed preflight. Promoted or retired patches and newer passing matches are evidence for review, never proof of resolution. Sizes exclude suite overhead. Removable bytes are upper bounds before writing the compressed archive. Active captures have unknown sizes.

To confirm, supply the listed capture IDs to `archive --review --yes`. For experiments and diagnostics also pass `--resolved` after checking that the investigation is complete. No scheduled cleanup runs. Compaction retains results and history but **permanently discards raw traces and output tensors**. Those captures can no longer be replayed or compared tensor by tensor. See [retention rules](../AGENTS.md#run-retention).

### Legacy recovery

Historical captures remain readable. Revisions before snapshot support require their original CLI. Preserve the old commits, campaign refs, manifests and build roots. For a legacy local campaign, restore its exact commit and branch, compiler pins and original store in an independent recovery checkout. For legacy managed execution, restore that revision's group marker and managed workspace using its `workspace init` before resuming. Never override source checks or rewrite saved campaign identities.

## Report recovery

When a campaign worker finishes successfully, Workbench verifies the phase sequence and required files, then records a SHA-256 checkpoint over the capture configuration, worker log, inputs, tensors, graphs and raw traces. Pausing can stop report generation once this checkpoint exists. Resume rechecks provenance and file contents before rebuilding the report in the same attempt. Changed inputs stop recovery. Interrupted simulations and older captures without a checkpoint still require a new attempt.

Recovered reports retain the original execution measurements and use `report_recovered` in compilation data. Their interrupted wall time is excluded from runtime estimates. NoC report generation processes one dispatch at a time and atomically publishes the full set of link metrics. Interactive trace loading still retains all transfers.

## Overlapping captures

`benchmark validate` and `benchmark run` accept `--overlap`. For a custom campaign set `"overlap": true` at the top level. This opts all fixed TT-XLA stages into one queue. Use at least two independent stages, the same static worker cap and no fail-fast. Sweeps, matrices, adaptive workers and stages using `from` or `confirm` require the normal ordered execution path.

Workbench prepares builds sequentially under the stack lock. A matching build and option set shares one preparation and smoke check. Each stage keeps its own suite, provenance, patch snapshot, measurements and exports. Eligible inference captures run first; lightweight training fills spare capacity within the common RAM budget. ResNet-18 and AlexNet training run alone at the end. TT-Crank coverage follows separately. Report processing normally retains the capture's worker slot and RAM reservation.

Add `--async-reports` to `--overlap` (custom campaign: `"async_reports": true`) to release the simulation slot after a successful execution checkpoint. One reporter processes these captures in order of handoff. Waiting and running reports retain their full RAM reservations until publication. Exclusive training still runs alone through reporting. Unverified and failed executions report inline. [Pause and recovery](#report-recovery) use the same checkpoint checks. Asynchronous and inline schedules have separate comparison identities.

`benchmark report ID --json` includes `schedules` for new fixed queues. Elapsed time runs from queue setup through the last publication, excluding compiler preparation and exports. Slot utilization measures occupied worker time divided by elapsed time and the worker cap. The first passing inference time includes its report. `report_overlap` records overlapping reporter and worker intervals. `compilation ID --json` separates report queue time (`report_wait_s`), processing (`report_s`) and peak RSS (`report_peak_bytes`).

The combined estimate uses the same queue and requires historical durations for all captures, including report times for asynchronous schedules. It excludes build setup and models the single reporter separately. On interruption, resume uses the individual stage journals and finishes outstanding work in stage order. Shared and ordinary scheduling have separate ranking identities. Compare device cycles with the same scheduling policy and cap on both builds.

## Tier comparisons

[Benchmark tiers](../benchmarks/README.md#benchmark-tiers) use the same campaign IDs, status, recovery and export commands as custom campaigns. Full runs TT-XLA, TT-Crank or both (default). The coordinator validates and freezes sources only for selected frontends. When both are selected it runs the groups sequentially and tracks separate build IDs. A workload failure remains visible and does not block the next Full group. Setup errors and changes to sources, patches or builds still pause it.

- **Focus and Tune:** BF16, one warm-up and one measured training step with device timing. Cycle-only results are provisional. [Inference sweeps](#screening-and-confirmation) require explicit inference coverage and add confirmation by default. Training stays outside the sweep when both modes are selected.
- **Full:** always separate inference and native training captures, each with one timed step without warm-up or NoC. Compare these cold steps separately from earlier warmed or NoC-instrumented captures. TT-Crank defaults to aligned eager execution and runs serially because its native cache writes directly to the final path.
- **All tiers:** TT-XLA uses the same worker cap (default six) for controls and candidates within the [RAM budget](#worker-memory). Use `--workers 1` for host timings and comparisons with earlier single-worker Full captures.
- **TT-XLA:** all tiers use level 1, HiFi4 and FP32 accumulation for every model in both modes. Overrides apply to the entire candidate. Explicit level-2 tuning sweeps keep level 2 on both inference builds. Use a custom image suite for NHWC experiments. Saved profiles retain their settings.
- **Controls:** fixed XLA settings add a run of the tier defaults. Optional patches add an unpatched control with the same native settings. Sweep trials use their own `control` when available. Keep patch-dependent settings on the isolated build. Review ResNet-18 results before approving a patched Full.

For a change shared by both frontends, capture Full with both before and after it. Use `tt-profile benchmark report AFTER --baseline BEFORE` to compare median step span within each shared frontend. Earlier Full baselines include both. Savings are `100 × (before − after) / before`. Both comparisons must be [eligible and matched](#comparability), with the same fixtures and models across frontends, to report a gain on both. When both are selected, XLA options and patches leave Crank on its standard build; their transfer is unsupported. Missing timings and failed checks never earn a speedup. Campaign ZIP exports include within-benchmark comparisons in `report.json` and `comparisons.csv`.

## Stage dependencies

Each stage has a unique `id` and one input:

| Input | Selection |
|---|---|
| `config` | Suite object or preset path relative to the campaign file. |
| `from` | Fastest eligible trial per comparable group in an earlier stage. `variant` requires a specific trial; `selection` can require a pinned `preferred` or `baseline` result. Missing qualifying results pause the campaign. |
| `confirm` | Shortlist from an earlier screen. Only scheduling overrides are allowed. |

`where` filters original profiles before ranking. `set` overrides selected fields. `patches` replaces the [ordered sets](../patches/README.md#isolated-builds); `[]` selects the standard build. Independent [sweeps](../projects/profiler/src/profiler/sweeps.py) start from the same profiles. An explicit `matrix` replaces `sweeps`; invalid or duplicate trials fail validation. See the [ResNet-18 example](../benchmarks/campaigns/resnet18-campaign.json).

## Screening and confirmation

| TT-Sim inference | Requested workers | Warm-up | Measured | Instrumentation |
|---|---:|---:|---:|---|
| Screen | 6 | 1 | 1 | Device timing without detailed NoC |
| Confirm | 6 | 1 | 3 | Full trace with NoC |

Confirmation keeps the three fastest eligible variants per workload and sweep plus a passing `control` outside the shortlist. It inherits pinned patches and adaptive scheduling unless scheduling is overridden. Explicit worker limits apply. Instrumentation changes kernel code: use matched full traces for gains and verify finalists and unpatched controls with one worker.

## Comparability

The [leaderboard](../packages/tt-trace/src/tt_trace/ranking.py) ranks current attempts by median full-step [device span](#measurement-limits). Match model and fixture hashes, input size, batch, mode, precision, fidelity, accumulation, layout, executor, stack, step counts, workers and instrumentation. Rank standard and patched builds separately. Record intentional differences. Fused SDPA has separate fidelity and accumulation evidence. A mismatch or missing value on a measured dispatch excludes an explicit request. Streaming overrides form separate workload groups. The leaderboard rechecks historical `attention-permute` trials against saved events without rewriting manifests.

Require stable sources, verified build and patch identities, complete timings, zero fallbacks and passing [default checks](#numerical-checks) including training quality where applicable. Exclude diagnostics. Compare host times only with one worker and equivalent cache state. XLA compilation and TT-Metal JIT times can overlap.

Captures keep private copies of verified CPU fixtures shared across matching sources, environments, shapes, seeds, precision and backward modes. TT-Metal kernel reuse also depends on build identity, overrides, instrumentation and profiler buffers. Workers quarantine interrupted or altered caches.

Use each attempt's `manifest.json` for source and build identities. Suite provenance describes the original capture. `SUITE_ID:KEY@RERUN_ID` identifies a rerun of `SUITE_ID:KEY`. Version 1 `steps` included warm-ups; version 2 records warm-up and measured counts separately.

## Numerical checks

The model, inputs and eager CPU reference share a dtype (BF16 by default on TT-Sim, FP32 on CPU). At every step, including warm-ups, each tensor must match the reference shape, be finite and pass both `allclose` and relative L2 checks. Relative L2 is `‖actual − reference‖₂ / max(‖reference‖₂, 1e-12)`.

| Precision | Absolute tolerance | Relative tolerance | Relative L2 limit |
|---|---:|---:|---:|
| FP32 | 1e-5 | 1e-5 | 1e-5 |
| BF16 | 0.125 | 0.05 | 0.04 |

Forward cosine is the FP64 dot product of the flattened tensors divided by their L2 norms, clamped to [−1, 1]. It is diagnostic only. Missing, incompatible, non-finite or empty tensors and norms ≤1e-12 give no cosine. The reference is eager CPU for capture checks and the selected control for `tt-profile compare`. Benchmark reports show minimum `y` and aggregate parameter-gradient cosines separately, requiring all steps including warm-up. `benchmark report ID --refresh-cosines` fills missing forward cosines in completed captures from retained tensors after verifying the CPU hash and existing checks. It leaves manifests, grades and prior exports unchanged. Archived tensors cannot be replayed.

The provisional [gradient rating](../projects/profiler/src/profiler/gradients.py) combines parameter gradients into one vector per backward step, excluding `x.grad`. The norm ratio divides the candidate L2 norm by the reference norm. The worst step, including warm-ups, determines the rating. A passing rating cannot override a strict mismatch or establish training convergence.

| Rating | Overall cosine | Each parameter cosine | Overall norm ratio |
|---|---:|---:|---:|
| Pass | ≥ 0.999 | ≥ 0.99 | 0.95–1.05 |
| Warning | ≥ 0.99 | ≥ 0.95 | 0.90–1.10 |

The first matching row applies. Missing, incompatible or non-finite gradients and results outside both rows fail. If both norms are ≤ 1e−12, maximum absolute error must meet the absolute tolerance. One near-zero norm alone fails.

### Elementwise failure changes

`tt-profile compare CONTROL CANDIDATE` keeps the direct comparison and its exit status. When both runs share the model, fixture, eager tensor hashes, precisions, backward path, step counts, probes and limits, it also compares each value to the common eager CPU value. Both saved CPU tensor files must match their fingerprints.

**New** positions fail only on the candidate, **resolved** only on the control, and **persistent** on both. Within persistent failures, **worsened** means a larger absolute error and **unchanged** means the exact same result. Missing, non-finite or incompatible tensors have no counts. Relative L2, ReLU masks and parameter quality remain separate checks. Check build provenance and matching settings before attribution.

Trace Explorer's **Checks** view reads `reports/against-*.json` when opening the candidate. Selecting a control adds these counts to each matching step, phase and tensor and to the filtered JSON and CSV exports. The original CPU checks and rankings are unchanged.

### ReLU probes

Probes require compiled native training. TT-XLA needs the metadata executor. TT-Crank collects additional outputs at the AOT boundary and removes them before handing the original results back to autograd. For each call, the positive output mask must match the CPU reference. `grad_in` must equal `grad_out` exactly where the worker's own output is positive and zero elsewhere. `mask_error_pct` measures the share of squared `grad_in` error at changed mask positions. It is undefined for zero error and cannot establish causation. Probes stay outside the parameter aggregate. Probe runs are excluded from timing comparisons, rankings and automatic archiving.

### BatchNorm probes

On compiled TT-Crank training, `--probe-batchnorm PATTERN` records the layer input, output, incoming gradient and input gradient. It can run alongside `--probe-relu`. Use single-use, affine `BatchNorm2d` modules with independent parameters. Ambiguous graph boundaries fail the capture. `tt-profile analyse ID --probes` shows two distinct checks:

- `batchnorm:` compares values along the original eager and device paths.
- `local:` runs CPU BatchNorm on the captured device input and incoming gradient, using the fixture's weight and bias and the layer's epsilon. It checks the output, input gradient and both parameter gradients. This isolates local arithmetic from differences arriving at the layer. Running buffers are outside this check.

The original model tensors keep their eager reference. Probe rows use the same strict limits and stay out of aggregate parameter statistics. Extra outputs can affect compilation. `tt-profile compare PLAIN PROBED --model-only` excludes diagnostic tensors and verifies the remaining CPU references before attributing changes in failures. This comparison does not change either run's strict result or ranking eligibility.

## Measurement limits

[Benchmark medians](../packages/tt-trace/src/tt_trace/benchmarks.py) exclude warm-ups and require a value for every measured step. Ranges use available samples. Missing values appear as JSON `null` or blank CSV cells. Identified compiler mock dispatches and their pools are excluded; untimed calls remain. Increasing profiler buffers to recover missing timings costs host RAM.

**Grouped history** selects the current model, shape, backend, mode, stack, optimisation level and precision. Each point uses the median of eligible capture medians, one vote per capture. Its range spans those medians. Grouping requires the same Workbench revision, build, tier, purpose, patches, compiler settings and [ranking workload](../packages/tt-trace/src/tt_trace/ranking.py), including fixtures, workers and instrumentation. Groups appear at their first capture. Lines join adjacent eligible points in the same configuration. Excluded captures keep their raw measurements as separate points; missing values leave gaps. Concurrent host timings are excluded from grouping.

**Performance comparisons** use `100 × (current − reference) / reference`. Previous means the last eligible group for a different Workbench commit in the filtered history. Compiler revisions can change, but model and fixture hashes, tier, settings, instrumentation and worker policy must match. The baseline uses the selected capture's own median even when filtered out. Invalid, missing, incompatible or zero references give no percentage. Lower cycle counts are improvements. Core participation has no assumed direction.

History JSON and CSV retain each filtered capture, all phase metrics, workload and group IDs, membership, range, aggregate, previous revision, group changes, raw capture comparisons and exclusion reasons. Individual mode keeps the selected workload and shows one point per capture. History aggregation never changes the leaderboard or baseline comparisons.

| Per-step metric | Calculation and coverage |
|---|---|
| Device span | Last dispatch end minus first start in cycles, including gaps. Requires complete timing on one device. Gaps alone cannot establish idleness. |
| Dispatch cycles | Sum of all dispatch durations. Overlap can make this exceed span. Missing timing invalidates the sum. Layer costs attribute whole dispatches. |
| Synchronised host time | Sum of all requested phase times in ns, including compilation and instrumentation when present. |
| Calls and kernels | CPU operations or simulator dispatches. Kernel counts require compute and data-movement inventories for every call. |
| NoC payload | Bytes injected across both networks, counting multicast once per command. Requires traffic records for every dispatch. |
| Core participation | 100 × summed active Tensix cores / summed available cores for calls with activity records. Busy time is unknown. |
| Padding overhead | 100 × (padded − logical bytes) / logical bytes over calls with known sizes and a nonzero total. |
| Peak live memory | Largest sum of live bytes across tracked pools at any dispatch timestamp. Requires pools and timestamps; scratch and circular buffers can be absent. |

NoC rates divide payload by the BRISC/NCRISC kernel tick window, which can differ from dispatch cycles. **Estimated link demand** divides the routed bytes per tick on one directed link by its assumed capacity. The default 60.9 B/tick uses [TT-NPE's Blackhole model](https://github.com/tenstorrent/tt-npe/blob/main/tt_npe/data/device/models/blackhole.yaml). The [reference simulator](https://github.com/tenstorrent/ttsim/blob/8cad2b0c48340f5de6f6ab9b80be13a85ce16b2d/src/tile.cpp#L1395) handles transfers directly. Command timestamps cannot establish physical link utilisation or stalls. For example, 257% represents 2.57× the assumed capacity. Clock-scaled bandwidth (B/tick × MHz / 1000 in GB/s) also requires separate hardware validation.

Direct connections show the busiest link on their route. Dual and imbalance colour scales and peak bars saturate at 100% (100 percentage points for imbalance). JSON and CSV retain uncapped `pressure_pct` and `demand_ratio` for links and endpoint pairs, plus each NoC's peak per operation.

Chip **Time** windows start at the first filtered command's issue tick. Each includes its start and excludes the next window's start. Equal ticks stay together and gaps may contain no commands. Playback speed and hover delay are display settings. Pulses illustrate direction, not packet latency. Rates and demand for a subset still use the whole dispatch tick span; incomplete kernel markers leave those metrics unavailable.

JSON and CSV export all commands for each selected dispatch, independent of the map's pin or slider. `flow_index` joins transfers to flows within an event, numbered from zero in first-issue order by NoC, payload source and destinations. `first_tick` and `last_tick` are inclusive issue timestamps. Hover depth counts endpoint transfers, including a multicast branch as one transfer regardless of intermediate routers.

### Dispatch memory

The optional [memory-occupancy hook](../patches/candidates/memory-occupancy/README.md) samples allocator reservations and program-local storage by physical device and dispatch ID. The **Memory** overlay and `occupancy` JSON/CSV rows use 100 × tracked bytes / physical bank capacity from the saved SoC descriptor. Each L1 bank combines allocator, local circular buffer and dataflow/scratch bytes. Multiple DRAM ports share one channel sample. Lockstep reservations can be identical across banks with very different traffic.

The ring shows the linear fraction, capped at 100%; red begins at 90%. In recorded and link-demand views the centred disk area shows the fraction reserved. In [liquid playback](#data-residency) the rim stays visible and the fill represents observed data. Exports retain uncapped values. Dashed rings and nulls mean missing placement or capacity. Missing dispatches never inherit prior levels. Seeking samples the selected dispatch, including when its TT-NPE timeline is unavailable. Within-dispatch traffic cannot establish queue fill, frees or additional allocations.

Older `allocations.csv` files with explicit physical `device` and `core_x`, `core_y` or `channel` columns can supply located buffer bytes at `tracy_ns` (`alloc_ns` inclusive, `free_ns` exclusive; negative means still live). Aggregate Tracy pools remain separate. Never sum these with reservations, spread aggregate bytes evenly or infer physical IDs from mesh IDs.

### TT-NPE timelines

[TT-NPE](setup.md#optional-tt-npe) estimates demand for single-chip Blackhole device 0. Dispatch cycle zero is the earliest retained NoC record. The importer excludes TT-Metal's own `PROFILER-NOC-QUICK-PUSH` and `-SEND` flush markers, which can be unpaired, and keeps CB events outside TT-NPE. The original trace, kernel markers, command order and timestamps are preserved. The step slider concatenates visible dispatches in report order, including the final completion or later recorded CB event. With no NoC commands, `recorded_only` identifies the recorded kernel window or CB events. These intervals play without simulated traffic and are counted separately from validated timelines. An unavailable dispatch reserves one slider position and stops playback. This display clock omits gaps and overlap between dispatches. TT-NPE leaves TT-Sim execution, device spans and rankings unchanged.

The fast congestion model applies demand across the route for each timestep. The [Workbench multicast correction](../projects/profiler/src/profiler/npe-multicast.patch) unions the directed torus paths to all worker sinks, counting shared links once. Routing to a rectangle edge can miss receivers across a wrap or add branches into columns without workers. Both fabrics must pass the independent route check before publication. Previously validated cache entries remain readable; `npe_playback.routing_patch` identifies corrected builds. Even at one cycle per timestep, packet positions and link stalls are unknown. [Memory](#dispatch-memory) is sampled separately. Changing resolution can change the estimates. Link width saturates at 60.9 B/cycle. TT-NPE omits demand at or below 0.001 B/cycle. Tile pins select endpoint traffic, including all ports of the same DRAM channel. Link pins select transfers traversing that hop. Visible links retain total demand from all traffic sharing them. **Peak** visits the 100 highest local maxima of link demand within dispatches, excluding injection and absorption ports. A link pin restricts this search to that link. Each plateau counts once, with ties in timeline order.

The [native worker](../packages/tt-trace/src/tt_trace/npe/worker.py) extends the estimator's statistics window through its cycle limit to retain transfers whose modelled start follows the final profiler marker. Workbench discards aggregate rates based on that window. It checks command IDs, bytes, endpoints, routes and timeline coverage before publishing each result. Stateful commands use the issuing RISC's preceding setup on that NoC; this can recover bytes absent from the recorded command totals.

Performance JSON and CSV include `npe_frames` and `npe_transfers` for the selected events and all resolutions loaded into the current Explorer run. Join `active_transfers` to `id` by event and resolution. `command_index` maps to recorded issue order. Frame intervals exclude `end_cycle`; `link_demand` entries are `[device, y, x, lane, bytes_per_cycle]`. `npe_playback` preserves the last loaded selection per pane, with its pin, network, visible transfer IDs, peak and pinned demand, and missing results. Add `offset` to `start_cycle` for the frame's slider position. Filtering the export preserves these original offsets.

### Data residency

**Liquid flow** uses disk area proportional to bytes. L1 Auto sets a full disk to the largest resident byte count on any one core in the selected step or dispatch. All cores and moving drops share this scale throughout playback, including when pinned. A full disk reaches 97% of the tile radius. At 1× the reference is physical L1 or channel capacity; small drops can be subpixel. GDDR Auto uses one labelled area multiplier across all channels and dispatches, the largest power of two up to 2²⁰ keeping the peak fill at or below half the disk, with a minimum of 1×. Either scale can be set independently. Display saturates at a full disk; the rim always shows the physical reservation fraction. Viscosity stretches the drop while preserving area. Only demand trails fade. A multicast has one modelled completion. Each receiver takes a copy at its router and the copies reach their tile centres together at that completion.

Reads establish source data at issue. Copies preserve the source and add one addressed range per receiver on simulated completion. Overlapping writes count once. [Instrumented](../patches/candidates/data-residency/README.md) CB pushes publish ranges and pops release them. Reserve alone publishes nothing. Recorded events use their original ticks relative to the dispatch origin. A late simulated arrival cannot restore bytes popped since issue. These clocks do not model compute stalls caused by network congestion.

The reconstruction covers observed ranges only. Missing addresses produce a labelled delivery estimate that can count overwrites more than once. Between adjacent dispatches in a step, bytes persist only within matching bank ranges and a continuous Tracy allocation lifetime. Gaps, filtered-out calls and unverified lifetimes break continuity. Network and pin filters change the visible flows only. `residency` JSON/CSV rows preserve the per-bank changes, their cycle, command or CB, area gain and estimated status.

## Worker memory

Static scheduling budgets available RAM at startup minus 1 GiB, using [model reservations](../models/src/tt_experiments/__init__.py) and allowing at least one worker. TT-Sim ResNet-18 and AlexNet training run alone. Adaptive scheduling is opt-in. Match its mode, cap and RAM target across runs.

Adaptive admission samples host and cgroup resources every second. It starts up to six workers within reservations, then adds one at a time after memory stabilises. The default 80% target is soft. Each launch must leave at least 4 GiB and 10% free on both host and cgroup. Swap or memory pressure suspends launches. Missing telemetry limits concurrency to one worker.

Compare reservations with peak host RSS and check `resources.csv` for actual concurrency. Peak RSS is the largest high-water mark across fixture, worker and reporting processes. It excludes compiler children and Tracy. Workers can exceed reservations; interrupted captures may miss the peak. Workers have no default deadline.

## Recovery

`output/runs/campaigns/ID/` holds frozen inputs, state and stage exports. Pause drains active captures. Resume verifies sources, settings, patches and builds before reusing completed stages. Restore changed sources or start a new campaign. Check for orphan workers after crashes. Cancellation is final.

Default free-space thresholds are 24 GiB per stage and 36 GiB before first use of each patched build, including cached builds. Actual usage varies. Review [run retention](../AGENTS.md#run-retention) before large searches.
