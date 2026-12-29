# Benchmark campaigns

A [campaign](../benchmarks/README.md#campaigns) freezes an ordered sequence of
suites. Validation projects trial counts; measured results determine which
trials advance. Each stage uses one build. Independent TT-XLA stages can
share a worker pool.

## Isolated execution

In [grouped worktrees](setup.md#grouped-worktrees), launch official benchmarks
from `main`. Investigate patches locally on `candidate`. The CLI and Explorer
apply these defaults to TT-Sim, previews, builds and cache management. CPU
profiles stay local. Resume campaigns from their original store with the
saved execution identity.

Use `--local` for a checkout's private installation. `--allow-dirty` also
selects local execution and records local changes. In other layouts,
request `--isolated` explicitly. Workbench manages
one detached sibling of the primary checkout (`<repo>-bench`, or `bench`
for [grouped worktrees](setup.md#grouped-worktrees)), shared by
linked Git worktrees. It pins a commit before waiting for the workspace,
syncs a separate Python environment from `uv.lock` and runs the selected
revision's CLI. Only use trusted revisions: even validation runs their code.

```bash
uv run tt-profile workspace init
uv run tt-profile workspace verify
uv run tt-profile benchmark validate full --frontend xla --isolated
```

Isolation defaults to a clean `HEAD`. With local edits, specify `--revision HEAD`
to explicitly exclude them. Use the preview's full SHA with `--revision` to
run exactly that version. Isolation requires a revision with workspace
support and rejects `--allow-dirty`. Campaign files and suite presets must
be committed inside the checkout; their paths are resolved in the pinned
tree. Interactive profile settings can also be passed as JSON on stdin.

The launcher's `--output` determines the destination even with `--isolated`.
With `candidate` registered, Explorer, capture references, patch snapshots
and benchmark baseline lookup can read both `output/runs` and
`output/experiments`. Duplicate IDs require explicit paths for run comparisons.
Select the owning store for management, reruns, leaderboards and campaign
status. External stores are independent.

Tier campaigns record their tier. Candidate work defaults to `candidate`;
ad hoc captures elsewhere default to `diagnostic`. Use `--purpose verification`
for a standard-build check and `--investigation NAME` to connect related
targeted captures. Labels affect browsing only. See [history](../projects/README.md#trace-explorer).
Compiler sources, writable builds, caches and the virtual environment stay
private to the managed checkout. See [stack setup](setup.md#isolated-stack).
Do not link `output/` or `.venv` between checkouts.

`workspace status` shows the checkout and revision. Captures wait for a busy
workspace; validation and management commands report contention immediately.
The workspace lock passes to the background coordinator. A separate TT lock
serialises builds and TT jobs across linked worktrees of this repository.
Independent clones and direct invocations of upstream tools lack that lock.

Pause, cancel and resume use the normal campaign ID. Resume verifies the
local `refs/tt-workbench/campaigns/<ID>` pin, restores the recorded revision
and checks the environment and sources again. Keep these refs for recovery.
Changes in the development checkout do not affect execution. Changes inside
the managed worktree can invalidate captures; Workbench refuses to overwrite
local edits, a manually moved HEAD or an unregistered directory.

## Report recovery

When a campaign worker finishes successfully, Workbench verifies the phase
sequence and required files, then records a SHA-256 checkpoint over the
capture configuration, worker log, inputs, tensors, graphs and raw traces.
Pausing can stop report generation once this checkpoint exists. Resume
rechecks provenance and file contents before rebuilding the report in the
same attempt. Changed inputs stop recovery. Interrupted simulations and
older captures without a checkpoint still require a new attempt.

Recovered reports retain the original execution measurements and use
`report_recovered` in compilation data. Their interrupted wall time is
excluded from runtime estimates. NoC report generation processes one
dispatch at a time and atomically publishes the full set of link metrics.
Interactive trace loading still retains all transfers.

## Overlapping captures

`benchmark validate` and `benchmark run` accept `--overlap`. For a custom
campaign set `"overlap": true` at the top level. This opts all fixed TT-XLA
stages into one queue. Use at least two independent stages, the same static
worker cap and no fail-fast. Sweeps, matrices, adaptive workers and stages
using `from` or `confirm` require the normal ordered execution path.

Workbench prepares builds sequentially under the stack lock. A matching
build and option set shares one preparation and smoke check. Each stage
keeps its own suite, provenance, patch snapshot, measurements and exports.
Eligible inference captures run first; lightweight training fills spare
capacity within the common RAM budget. ResNet-18 and AlexNet training run
alone at the end. TT-Crank coverage follows separately. Report processing
normally retains the capture's worker slot and RAM reservation.

Add `--async-reports` to `--overlap` (custom campaign: `"async_reports": true`)
to release the simulation slot after a successful execution checkpoint.
One reporter processes these captures in order of handoff. Waiting and
running reports retain their full RAM reservations until publication.
Exclusive training still runs alone through reporting. Unverified and
failed executions report inline. [Pause and recovery](#report-recovery)
use the same checkpoint checks. Asynchronous and inline schedules have
separate comparison identities.

`benchmark report ID --json` includes `schedules` for new fixed queues.
Elapsed time runs from queue setup through the last publication, excluding
compiler preparation and exports. Slot utilization measures occupied worker
time divided by elapsed time and the worker cap. The first passing inference
time includes its report. `report_overlap` records overlapping reporter and
worker intervals. `compilation ID --json` separates report queue time
(`report_wait_s`), processing (`report_s`) and peak RSS (`report_peak_bytes`).

The combined estimate uses the same queue and requires historical durations
for all captures, including report times for asynchronous schedules. It
excludes build setup and models the single reporter separately. On interruption, resume uses
the individual stage journals and finishes outstanding work in stage order.
Shared and ordinary scheduling have separate ranking identities. Compare
device cycles with the same scheduling policy and cap on both builds.

## Tier comparisons

[Benchmark tiers](../benchmarks/README.md#benchmark-tiers) use the same
campaign IDs, status, recovery and export commands as custom campaigns.
Full runs TT-XLA, TT-Crank or both (default). The coordinator validates and
freezes sources only for selected frontends. When both are selected it runs
the groups sequentially and tracks separate build IDs.
A workload failure remains visible and does not block the next Full
group. Setup errors and changes to sources, patches or builds still pause it.

- **Focus and Tune:** BF16, one warm-up and one measured training step with
  device timing. Cycle-only results are provisional.
  [Inference sweeps](#screening-and-confirmation)
  require explicit inference coverage and add confirmation by default.
  Training stays outside the sweep when both modes are selected.
- **Full:** always separate inference and native training captures, each with
  one warm-up and three measured steps with NoC. Earlier single-mode Full
  campaigns keep their recorded coverage. TT-Crank defaults
  to aligned eager execution and runs serially because its native cache
  writes directly to the final path.
- **All tiers:** TT-XLA uses the same worker cap (default six) for controls
  and candidates within the [RAM budget](#worker-memory). Use `--workers 1`
  for host timings and comparisons with earlier single-worker Full captures.
- **TT-XLA:** all tiers use level 1, HiFi4 and FP32 accumulation for every
  model in both modes. Overrides apply to the entire candidate. Explicit
  level-2 tuning sweeps keep level 2 on both inference builds. Use a custom
  image suite for NHWC experiments. Saved profiles retain their settings.
- **Controls:** fixed XLA settings add a run of the tier defaults. Optional
  patches add an unpatched control with the same native settings. Sweep trials
  use their own `control` when available. Keep patch-dependent settings on
  the isolated build. Review ResNet-18 results before approving a patched Full.

For a change shared by both frontends, capture Full with both before and after it.
Use `tt-profile benchmark report AFTER --baseline BEFORE` to compare median
step span within each shared frontend. Earlier Full baselines include both.
Savings are `100 × (before − after) / before`.
Both comparisons must be [eligible and matched](#comparability), with the
same fixtures and models across frontends, to report a gain on both.
When both are selected, XLA options and patches leave Crank on its standard build;
their transfer is unsupported. Missing timings and failed checks never earn
a speedup. Campaign ZIP exports include within-benchmark comparisons in
`report.json` and `comparisons.csv`.

## Stage dependencies

Each stage has a unique `id` and one input:

| Input | Selection |
|---|---|
| `config` | Suite object or preset path relative to the campaign file. |
| `from` | Fastest eligible trial per comparable group in an earlier stage. `variant` requires a specific trial; `selection` can require a pinned `preferred` or `baseline` result. Missing qualifying results pause the campaign. |
| `confirm` | Shortlist from an earlier screen. Only scheduling overrides are allowed. |

`where` filters original profiles before ranking. `set` overrides selected
fields. `patches` replaces the [ordered sets](../patches/README.md#isolated-builds);
`[]` selects the standard build. Independent [sweeps](../projects/profiler/src/profiler/sweeps.py)
start from the same profiles. An explicit `matrix` replaces `sweeps`; invalid
or duplicate trials fail validation. See the [ResNet-18 example](../benchmarks/campaigns/resnet18-campaign.json).

## Screening and confirmation

| TT-Sim inference | Requested workers | Warm-up | Measured | Instrumentation |
|---|---:|---:|---:|---|
| Screen | 6 | 1 | 1 | Device timing without detailed NoC |
| Confirm | 6 | 1 | 3 | Full trace with NoC |

Confirmation keeps the three fastest eligible variants per workload and
sweep plus a passing `control` outside the shortlist. It inherits pinned
patches and adaptive scheduling unless scheduling is overridden. Explicit
worker limits apply. Instrumentation changes kernel code: use matched full
traces for gains and verify finalists and unpatched controls with one worker.

## Comparability

The [leaderboard](../packages/tt-trace/src/tt_trace/ranking.py) ranks current
attempts by median full-step [device span](#measurement-limits).
Match model and fixture hashes, input size, batch, mode, precision, fidelity,
accumulation, layout, executor, stack, step counts, workers and instrumentation.
Rank standard and patched builds separately. Record intentional differences.
Fused SDPA has separate fidelity and accumulation evidence. A mismatch or
missing value on a measured dispatch excludes an explicit request. Streaming
overrides form separate workload groups. The leaderboard rechecks historical
`attention-permute` trials against saved events without rewriting manifests.

Require stable sources, verified build and patch identities, complete timings,
zero fallbacks and passing [default checks](#numerical-checks)
including training quality where applicable. Exclude diagnostics. Compare
host times only with one worker and equivalent cache state. XLA compilation
and TT-Metal JIT times can overlap.

Captures keep private copies of verified CPU fixtures shared across matching
sources, environments, shapes, seeds, precision and backward modes. TT-Metal
kernel reuse also depends on build identity, overrides, instrumentation and
profiler buffers. Workers quarantine interrupted or altered caches.

Use each attempt's `manifest.json` for source and build identities. Suite
provenance describes the original capture. `SUITE_ID:KEY@RERUN_ID` identifies
a rerun of `SUITE_ID:KEY`. Version 1 `steps` included warm-ups; version 2
records warm-up and measured counts separately.

## Numerical checks

The model, inputs and eager CPU reference share a dtype (BF16 by default
on TT-Sim, FP32 on CPU). At every step, including warm-ups, each tensor
must match the reference shape, be finite and pass both `allclose` and
relative L2 checks. Relative L2 is `‖actual − reference‖₂ / max(‖reference‖₂, 1e-12)`.

| Precision | Absolute tolerance | Relative tolerance | Relative L2 limit |
|---|---:|---:|---:|
| FP32 | 1e-5 | 1e-5 | 1e-5 |
| BF16 | 0.125 | 0.05 | 0.04 |

Forward cosine is the FP64 dot product of the flattened tensors divided by
their L2 norms, clamped to [−1, 1]. It is diagnostic only. Missing, incompatible,
non-finite or empty tensors and norms ≤1e-12 give no cosine. The reference
is eager CPU for capture checks and the selected control for `tt-profile compare`.
Benchmark reports show minimum `y` and aggregate parameter-gradient cosines
separately, requiring all steps including warm-up. `benchmark report ID
--refresh-cosines` fills missing forward cosines in completed captures from
retained tensors after verifying the CPU hash and existing checks. It leaves
manifests, grades and prior exports unchanged. Archived tensors cannot be replayed.

The provisional [gradient rating](../projects/profiler/src/profiler/gradients.py)
combines parameter gradients into one vector per backward step, excluding
`x.grad`. The norm ratio divides the candidate L2 norm by the reference norm.
The worst step, including warm-ups, determines the rating. A passing rating
cannot override a strict mismatch or establish training convergence.

| Rating | Overall cosine | Each parameter cosine | Overall norm ratio |
|---|---:|---:|---:|
| Pass | ≥ 0.999 | ≥ 0.99 | 0.95–1.05 |
| Warning | ≥ 0.99 | ≥ 0.95 | 0.90–1.10 |

The first matching row applies. Missing, incompatible or non-finite gradients
and results outside both rows fail. If both norms are ≤ 1e−12, maximum
absolute error must meet the absolute tolerance. One near-zero norm alone fails.

### Elementwise failure changes

`tt-profile compare CONTROL CANDIDATE` keeps the direct comparison and
its exit status. When both runs share the model, fixture, eager tensor
hashes, precisions, backward path, step counts, probes and limits, it
also compares each value to the common eager CPU value. Both saved CPU
tensor files must match their fingerprints.

**New** positions fail only on the candidate, **resolved** only on the
control, and **persistent** on both. Within persistent failures,
**worsened** means a larger absolute error and **unchanged** means the
exact same result. Missing, non-finite or incompatible tensors have no
counts. Relative L2, ReLU masks and parameter quality remain separate
checks. Check build provenance and matching settings before attribution.

Trace Explorer's **Checks** view reads `reports/against-*.json` when
opening the candidate. Selecting a control adds these counts to each
matching step, phase and tensor and to the filtered JSON and CSV exports.
The original CPU checks and rankings are unchanged.

### ReLU probes

TT-Sim probes require native training and the metadata executor.
For each call, the positive output mask must match the CPU reference.
`grad_in` must equal `grad_out` exactly where the worker's own output is
positive and zero elsewhere. `mask_error_pct` measures the share of squared
`grad_in` error at changed mask positions. It is undefined for zero error
and cannot establish causation. Probes stay outside the parameter aggregate.
Probe runs are excluded from timing comparisons, rankings and automatic archiving.

## Measurement limits

[Benchmark medians](../packages/tt-trace/src/tt_trace/benchmarks.py) exclude
warm-ups and require a value for every measured step. Ranges use available
samples. Missing values appear as JSON `null` or blank CSV cells. Identified
compiler mock dispatches and their pools are excluded; untimed calls remain.
Increasing profiler buffers to recover missing timings costs host RAM.

**Grouped history** selects the current model, shape, backend, mode, stack
and precision. Each point uses the median of eligible capture medians, one
vote per capture. Its range spans those medians. Grouping requires the same
Workbench revision, build, tier, purpose, patches, compiler settings and
[ranking workload](../packages/tt-trace/src/tt_trace/ranking.py), including
fixtures, workers and instrumentation. Groups appear at their first capture.
Lines join adjacent eligible points in the same configuration. Excluded
captures keep their raw measurements as separate points; missing values
leave gaps. Concurrent host timings are excluded from grouping.

History JSON and CSV retain each filtered capture, all phase metrics,
workload and group IDs, membership, range, aggregate, and exclusion reasons.
Individual mode uses one point per capture across configurations.
History aggregation never changes the leaderboard or baseline comparisons.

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

NoC rates divide payload by the BRISC/NCRISC kernel tick window, which can
differ from dispatch cycles. **Estimated link demand** divides the routed
bytes per tick on one directed link by its assumed capacity. The default
60.9 B/tick uses [TT-NPE's Blackhole model](https://github.com/tenstorrent/tt-npe/blob/main/tt_npe/data/device/models/blackhole.yaml).
The [reference simulator](https://github.com/tenstorrent/ttsim/blob/8cad2b0c48340f5de6f6ab9b80be13a85ce16b2d/src/tile.cpp#L1395)
handles transfers directly. Command timestamps cannot establish physical
link utilisation or stalls. For example, 257% represents 2.57× the assumed
capacity. Clock-scaled bandwidth (B/tick × MHz / 1000 in GB/s) also requires
separate hardware validation.

Direct connections show the busiest link on their route. Dual and imbalance
colour scales and peak bars saturate at 100% (100 percentage points for
imbalance). JSON and CSV retain uncapped `pressure_pct` and `demand_ratio`
for links and endpoint pairs, plus each NoC's peak per operation.

Chip **Time** windows start at the first filtered command's issue tick.
Each includes its start and excludes the next window's start. Equal ticks
stay together and gaps may contain no commands. Playback speed and hover
delay are display settings. Pulses illustrate direction, not packet latency.
Rates and demand for a subset still use the whole dispatch tick span;
incomplete kernel markers leave those metrics unavailable.

JSON and CSV export all commands for each selected dispatch, independent of
the map's pin or slider. `flow_index` joins transfers to flows within an
event, numbered from zero in first-issue order by NoC, payload source and
destinations. `first_tick` and `last_tick` are inclusive issue timestamps.
Hover depth counts endpoint transfers, including a multicast branch as one
transfer regardless of intermediate routers.

## Worker memory

Static scheduling budgets available RAM at startup minus 1 GiB, using
[model reservations](../models/src/tt_experiments/__init__.py) and allowing
at least one worker. TT-Sim ResNet-18 and AlexNet training run alone. Adaptive
scheduling is opt-in. Match its mode, cap and RAM target across runs.

Adaptive admission samples host and cgroup resources every second. It starts
up to six workers within reservations, then adds one at a time after memory
stabilises. The default 80% target is soft. Each launch must leave at least
4 GiB and 10% free on both host and cgroup. Swap or memory pressure suspends
launches. Missing telemetry limits concurrency to one worker.

Compare reservations with peak host RSS and check `resources.csv` for actual
concurrency. Peak RSS is the largest high-water mark across fixture, worker
and reporting processes. It excludes compiler children and Tracy. Workers can
exceed reservations; interrupted captures may miss the peak. Workers have
no default deadline.

## Recovery

`output/runs/campaigns/ID/` holds frozen inputs, state and stage exports.
Pause drains active captures. Resume verifies sources, settings, patches
and builds before reusing completed stages. Restore changed sources or start
a new campaign. Check for orphan workers after crashes. Cancellation is final.

Default free-space thresholds are 24 GiB per stage and 36 GiB before first
use of each patched build, including cached builds. Actual usage varies.
Review [run retention](../AGENTS.md#run-retention) before large searches.
