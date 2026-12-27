# Interpret a Trace Explorer profile

Open `summary.md` in the [exported ZIP](profile-capture.md#export-a-saved-run)
for coverage and ranked groups. Use the CSVs for individual metrics.

[Files](#version-1-archive) · [Compiler evidence](#optimisations) ·
[Device span](#bottlenecks-layers-and-device-span) · [Gradients](#checks-and-training-quality) ·
[History](#runs-dashboard-and-history-chart) · [Timeline](#timeline-charts) ·
[NoC](#chip--noc-arrows-and-heat) · [Comparisons](#compare-an-optimization)

## Check scope and correctness first

In `report.json`, check:

1. **Identity:** `format_version`, `run_id`, fixture and build hashes.
   `manifest.provenance.performance_patches` records ordered sets, file hashes
   and combined SHA-256. History rows include `performance_patches`,
   `performance_patch_sha256` and `patch_categories` for [all optional sets](../patches/README.md#saved-selections).
   An empty list and missing hash indicate the standard build.
2. **Correctness:** check `manifest.status`, `manifest.numeric_pass` and `checks`
   separately. Report affected tensors, steps, phases, maximum absolute and
   relative L2 errors. `training_quality` and `gradient_steps` describe recorded
   backward passes; convergence requires optimiser updates.
3. **Scope:** compare `totals.calls` with `run_calls`, then check
   [coverage per metric](#timeline-performance-pane). JSON `null` and blank
   CSV cells mean unavailable. Zero is a known value.

The viewer and exports exclude identified TT-Sim compiler mock dispatches
and their memory pools. `manifest.mock_dispatches` and `reports/mock_dispatches.json`
record exclusions. Unknown meshes and untimed calls remain visible. Original
event IDs can have gaps. Opening old captures corrects them in memory;
`tt-profile replay RUN_ID` updates the saved reports.

## Version 1 archive

| File | Contents and relationships |
|---|---|
| `summary.md` | Ranked groups, observations and interpretation notes for the selection. |
| `report.json` | Manifest, checks, totals, observations, data flow, CSV-equivalent arrays, pool peaks and available topology and NoC summaries. |
| `checks.csv` | One row per selected tensor check, including strict pass/fail and backward gradient metrics. Matches `checks` in JSON. |
| `gradient_steps.csv` | One row per selected backward step. Matches `gradient_steps` in JSON. |
| `totals.csv` | One row with `run_calls` and every field in `report.json` → `totals`, including the timeline's Performance values and coverage counts. |
| `operations.csv` | One CPU call or device dispatch per row in execution order. `number` is the one-based viewer position in the full run; `step` is zero-based. |
| `op_path.csv` | Model, pass, layer, compiler, runtime, execution and kernel blocks for all three Op path views, including hidden rows. |
| `steps.csv`, `phases.csv` | Totals by step and by `(step, phase)`. `whole_phase_host_ns` covers the entire pass even when filtering calls. |
| `layers.csv`, `by_operation.csv`, `hotspots.csv` | Totals by layer, operation, or `(layer, phase, operation)`. Multiple associated layers share a combined label. |
| `kernels.csv` | Kernel kind, name, source and statistics of enclosing dispatches. One dispatch can appear in several kernel groups. Never sum these rows as independent kernel timings. |
| `dataflow.json` | Selected events and runtime records, event-to-node associations, graph nodes and inputs, lowering sites and per-file IR dependencies. Graph definitions retain whole-run context. |
| `tensors.csv` | Input/output labels, dtype, logical and padded shapes, placement and byte counts per event. |
| `transfers.csv` | Recorded commands with timestamp, fabric, issuer, processor, source, destinations, bytes, available addresses, modeled distance and transport cost. |
| `flows.csv` | Chip flow summaries grouped by dispatch, fabric, payload source and receivers. |
| `links.csv` | Used directed router hops by event, NoC, `from` and `to`, including `wrap` and all arrow metrics. |
| `endpoint_pairs.csv` | Arrow metrics per event, NoC, payload source (`from`) and receiver (`to`). |
| `tiles.csv` | Per-event tile activity, traffic, available L1 usage, outgoing peaks, per-NoC measurements and differences by physical `xy` and `kind`. |
| `memory.csv` | Buffer lifetimes by pool and address. Filtered exports include buffers live at selected timestamps. Pool peaks cover the whole run. |

Join rows within a run by `event_id`. Parse group `event_ids` and other
structured CSV cells as JSON. In `dataflow.json`, join `events[].id` to
`associations[].event_id`, then follow `node_id` to the graph inputs. IR
keys are file-local; a shared marker can have several origins. Join raw
dispatches by `(device, dispatch_id)`. Live buffers satisfy
`alloc_ns <= tracy_ns < free_ns`; negative `free_ns` means no recorded free.

## Metric meanings

### Optimisations

Right-click the trace title and select **Optimisations**. Double-click a
setting or dispatch to jump to its first measured call in the selection.
`tt-profile analyse RUN_ID --export analysis.zip` produces `report.json`
and tables in CSV. Omit `--export` to print JSON. Performance ZIPs include
the same `optimisations` section and `optimisations_*.csv` tables.

`settings` compares requested values with observed attributes. `matched`,
`known` and `total` count dispatches across selected measured steps, excluding
warm-up. **Applied** matches all, **partial** matches some and **inactive**
matches none. Unavailable evidence or no explicit request is **unknown**;
no applicable operation in the selection is **inapplicable**. `dispatches`
links event IDs, kernels and attributes. Block height is 32 × activation
block tile rows. A forced reader attribute cannot establish the automatic
reader choice. `resolved` records the arguments passed to FX, PJRT and the
worker environment on new captures. Arguments alone cannot prove an effect.

`ir_counts` gives whole-graph operation counts and file:line references,
excluding duplicate runtime dumps. The inference folding check looks for
matching frontend BatchNorm, final convolution and prepared bias counts
with no remaining BatchNorm operation. This is structural evidence; it
cannot identify which pass caused a rewrite or prove individual fusion pairs.
Graph evidence stays global under filters. Old captures can lack arguments
or IR. `reports/optimisations.json` preserves new TT-Sim reports.

### Bottlenecks, Layers and Device span

In **Optimisations**, **Bottlenecks** ranks layer/pass/operation groups by
summed dispatch duration. **Layers** combines all operations in the same
layer and pass. Both sum selected measured calls only. `cycles` is blank if
any call lacks timing. `compute_cycles` groups convolution, matrix and
elementwise calls; `data_movement_cycles` groups layout, move/copy and halo
calls. These classify whole dispatches by operation name. They do not isolate
time spent inside individual kernels. `payload_bytes` counts injected NoC
bytes and `kernels` counts recorded launches, blank for incomplete data.
Calls with several sources keep the combined attribution. Unresolved and
compiler-generated calls remain separate. Double-click to visit the most
expensive dispatch in a group.

**Device span** partitions the interval from the first start to the last
end for each selected measured step and device. Each cycle belongs to one
operation class, `other_cycles`, `overlap_cycles` (multiple visible calls),
`hidden_cycles` (only filtered-out calls) or `gap_cycles` (no recorded call).
Missing boundaries invalidate the partition. A gap cannot establish device
idleness. Dispatch sums can exceed span when calls overlap.

The performance ZIP includes `optimisations_bottlenecks.csv`,
`optimisations_layer_costs.csv` and `optimisations_spans.csv` alongside the
same JSON rows. **Compare operations → Layers** lists regressions first;
`layer_changes.csv` reports candidate minus baseline, blank when either
side is missing. `ir_changes.csv` lists changes in whole-graph operation
counts. Inspect workload warnings before interpreting deltas.

```bash
uv run tt-profile analyse RUN_ID --baseline BASE_ID --module conv1 --export changes.zip
```

The CLI requires comparable eligible timings for `--baseline`. `--step`,
`--phase` and `--module` apply to both captures. Omit them for all measured
calls. Filtered reports keep the complete step span for context.

### Checks and training quality

**Checks** compares each saved tensor with its reference. The strict result
requires finite values, identical shapes, the configured elementwise tolerances
and relative L2 limit. It still determines `numeric_pass`, the suite result,
CLI exit codes and eligibility for performance regressions. The **Training
quality** column on **Runs** gives a separate, provisional rating. All steps,
including warm-ups, contribute. The worst rating wins.

Let `r` be the reference and `g` the candidate. For each backward step,
the overall metrics use all parameter gradients as one vector. The profiler
sums dot products, squared norms and counts across tensors, so large and small
gradients contribute according to their values. `x.grad` has its own row and
does not contribute to the parameter metrics.

| Checks column | Export field | Calculation |
|---|---|---|
| Cosine | `cosine_similarity` | `dot(g, r) / (‖g‖₂ × ‖r‖₂)`, unitless, from −1 to 1. |
| Norm ratio | `norm_ratio` | `‖g‖₂ / ‖r‖₂`, unitless. A value of 2 means twice the reference magnitude. |
| Sign flips % | `sign_disagreement_pct` | 100 × positions with strictly opposite signs / positions where either value is nonzero. Informational only. |
| Min cosine, lowest cosine parameter | `worst_cosine`, `worst_tensor` | Minimum defined parameter cosine and its tensor name for that step. `parameter_tensors` counts valid parameter tensors. |
| Gradient, quality | `gradient_quality`, `training_quality` | Parameter and step ratings respectively. Hover a cell for the saved details, including `gradient_reason` or `reason`. |

| Rating | Overall cosine | Each parameter cosine | Overall norm ratio |
|---|---:|---:|---:|
| Pass | ≥ 0.999 | ≥ 0.99 | 0.95–1.05 |
| Warning | ≥ 0.99 | ≥ 0.95 | 0.90–1.10 |

The first row meeting all three conditions applies. Falling outside both
rows, a missing gradient, incompatible shapes or any non-finite gradient
fails the step. Incomplete steps omit aggregate metrics. Norms ≤ 1e−12
are treated as zero: two such vectors use `max_abs ≤ atol`, and only one
such vector fails. Cosine is unavailable for either zero norm, norm ratio
for a zero reference norm and opposite signs for no active positions.
Forward-only runs and older captures have no rating. `tt-profile replay RUN_ID`
can calculate it from saved tensors without rerunning the model.

The Checks tables and trace exports select entire `(step, phase)` pairs
represented by matching calls, including when filtering by layer. A forward-only
selection has no gradient rows. `report.json` records the selected rating,
`gradient_limits` and the whole-run `manifest.training_quality`. In a history
ZIP, `history.json` and both check CSVs include `run`, `model`, `run_id` and
`attempt` to identify each current capture. `history.csv` includes its overall
`training_quality`.

### ReLU probes

[Capture probes](profile-capture.md#trace-relu-gradients) and inspect **Checks**
or run `tt-profile analyse RUN_ID --probes --module layer4.1.relu`. Filter
with `--phase` or `--step` and use `--export probes.zip` for JSON and CSV.
Rows follow graph execution order. `probe` identifies the module and its
one-based call. `role` is `input` or `output` in forward, then `grad_out`
(incoming gradient) or `grad_in` (gradient passed back to the input).

- **Mask changes** (`mask_changes`): number of output positions where
  `output > 0` differs from the CPU reference, out of `elements` positions.
- **Gate errors** (`gate_errors`): positions where the recorded `grad_in`
  differs from `grad_out` masked by the worker's own positive output.
- **Error at changed masks %** (`mask_error_pct`): percentage of total
  squared `grad_in` error at changed mask positions. Blank for zero total
  error. This measures overlap; earlier operations can also contribute.

Fields are blank on other rows or when required values are unavailable.
Probe tensors use the same strict limits as the original capture, with zero
mask changes and gate errors required. They stay outside the parameter
gradient aggregate. Diagnostic runs are excluded from timing comparisons,
rankings and automatic archiving. Trace and history exports include probe
rows in `checks.csv` and JSON.

### Runs dashboard and history chart

**Runs** plots median measured **Full step**, **Forward** or **Backward**
values, oldest first. Labels show TT-Metal commits (Workbench on CPU);
`*` indicates local changes. Red marks unsuccessful or changed-source captures.
Reruns update the point and revision in the original suite position. A missing
step suppresses the median; the range uses available samples.

**Export history** writes `history.json` (`metrics`, `samples`, `runs`),
`history.csv` and `samples.csv` for all matching models, phases and metrics,
including hidden ones. `candidate` and `baseline` are medians. `min`, `max`,
`covered` and `steps` describe the candidate. Cross-suite comparisons match
the full [model key](profile-capture.md#compare-variants-of-a-model). Rows
include `experiment` and optional `variant`. `archived` marks compacted
captures. Timing comparisons require matching `device_timing` and `noc`.

**Peak host RSS** (`peak_host_rss_bytes` in the manifest and history exports)
is the largest Linux resident memory high-water mark among the fixture,
worker and reporting processes. `host_rss_by_stage` gives each value in
bytes. The worker measures itself inside Podman. An interrupted worker may
only have its last sample. Missing values display as a dash. These figures
exclude other processes, including compiler children and Tracy, and cannot
be summed to obtain concurrent system usage.

**Adaptive workers:** suites save `resources.jsonl`; campaigns export
`resources` and `resources.csv` by stage, suite, attempt and sample time.
Static suites have no samples. Missing readings are absent or blank.

| Resource fields | Interpretation |
|---|---|
| `source`, `used_bytes`, `peak_used_bytes`, `growth_bytes` | Host or tightest cgroup; `total_bytes − available_bytes`, sampled maximum and estimated additional worker memory. |
| `cpu_pct`, `swapping`, `pressure` | Host tick deltas excluding idle and I/O wait, new swap-ins/outs and Linux memory stall averages. |
| `active`, `peak_workers`, `workers`, `queued`, `started`, `running` | Current and peak concurrency, cap, queue length, newly started keys and elapsed seconds per key. |
| `elapsed_s`, `ram_target`, `reason`, `wait_s` | Scheduler seconds, target percent, admission decision and minimum wait subject to stability. |

History metrics and samples include the current `run_id` and `attempt` (one
for the original capture). Metrics use that attempt's `started_at`, `commits`,
`dirty` and `build_id`. Missing capture details are left empty.
`manifest.json` → `benchmark` stores the `summary` by phase and metric, plus
`samples` with zero-based step numbers. Trace ZIPs include the same whole-run
benchmark in `report.json` → `benchmarks`, `manifest.benchmark.samples`,
`benchmarks.csv` and `samples.csv` even when the operation view is filtered.
Older captures without benchmark summaries show missing values until replay.

| History metric | Field | Per-step calculation |
|---|---|---|
| Dispatch cycles | `cycles` | Sum simulated dispatch durations in cycles. Requires timing for every selected dispatch. |
| Device span | `span_cycles` | Last end minus first start, in cycles, including gaps. Requires one device and complete timings. |
| Synchronized host | `host_ns` | Sum synchronized pass times in ns from `traces/phases.jsonl`, including compilation when present. All requested passes must be present. |
| Calls | `calls` | CPU operations or simulated dispatches, excluding identified mock work. |
| Kernel launches | `kernels` | Count compute and data-movement kernel records across dispatches. Missing inventories leave the count unavailable. |
| NoC payload | `payload_bytes` | Sum bytes injected on both networks. Requires traffic records for every dispatch. |
| Peak live | `peak_live_bytes` | Largest sum of live tracked pool bytes at a dispatch timestamp. Requires pools and timestamps. |
| Core participation | `core_pct` | 100 × summed participating Tensix cores / summed available cores for dispatches with activity. |
| Padding overhead | `padding_pct` | 100 × (padded − logical bytes) / logical bytes across dispatches with known tensor sizes. |

Warm-ups remain in the trace and numerical checks. Per-sample `timed_calls`,
`traffic_calls`, `core_calls` and `tensor_calls` describe contributing calls.
Unavailable values use JSON `null` and blank CSV cells. `delta` is candidate
minus baseline in metric units (percentage points for percentages).
`change_pct` is 100 × delta / baseline for nonzero baselines. `regression`
flags a relative increase above the selected threshold, except for core
participation, which has no preferred direction. Warnings suppress deltas
for incompatible fixtures, settings, instrumentation, failed checks or changed
sources. Concurrent host timings are excluded from regression comparisons.
Use **Compare operations** for individual trace settings and per-layer attribution.

### Timeline charts

Chart selection controls what is visible. The export includes all available
metrics for the selected calls. Unless indicated, fields below are in
`operations.csv` and `report.json` → `operations[]`. Missing inputs or a zero
denominator leave a rate unavailable. Group ratios use sums over calls with
both measurements.

| Timeline chart | Export fields | Units and interpretation |
|---|---|---|
| Duration | `start_cycle`, `end_cycle`, `cycles`, `cycle_pct` | Simulated cycles from earliest kernel start to latest end across cores and RISCs. Share uses summed complete spans in the selection. Overlap can make the sum exceed elapsed cycles. |
| Dispatch gap | `gap_cycles` | Cycles since the previous dispatch ended on the same device, before filtering. Missing or overlapping boundaries leave the gap unavailable. A gap alone cannot establish idle time. |
| Compute | `ops`, `mops` | Estimated logical work in MOp: `ops / 1,000,000`. A multiply-add counts twice. Padding and fused extras are excluded. |
| Throughput | `ops_per_cycle` | Estimated logical operations divided by simulated dispatch cycles. |
| Intensity | `ops_per_byte` | Estimated logical operations divided by recorded NoC payload bytes. |
| Data transfer | `read_bytes`, `write_bytes`, `payload_bytes` | Stacked reads and writes in bytes. The total counts multicast once per command. Reads return data from a remote source to the issuer. |
| NoCs · payload rate | `noc0_bytes_per_tick`, `noc1_bytes_per_tick`, `bytes_per_tick` | Each stacked series is `noc0_bytes` or `noc1_bytes` divided by `noc_ticks` in B/tick. `bytes_per_tick` is the total. Missing traffic or incomplete timing leaves all three rates unavailable. JSON also stores each rate in `noc[].networks[0 or 1].bytes_per_tick`, joined by `event_id`. |
| Busiest link | `busiest_link_bpt`, `shared_links` | Highest modeled directed-hop B/tick. `shared_links` counts hops used by multiple flows. Shared routes alone cannot establish simultaneous traffic or stalls. |
| Pinned link | `links.csv` or `links[]` → `bytes_per_tick` | Select the `device`, `noc`, `from` and `to` for a directed hop. Match each call by `event_id`. With valid NoC timing, an unused hop on that device contributes zero. |
| Core utilization | `active_cores`, `total_cores`, `core_pct` | `100 × active_cores / total_cores` measures Tensix participation. Math-unit occupancy remains unknown. Partial traces can undercount cores. |
| Logical tensor bytes | `logical_bytes` | Input and output sizes from logical shapes, including views. Repeated references can count the same storage multiple times. |
| Padded tensor bytes | `padded_bytes` | Input and output sizes using padded shapes, in bytes. |
| Padding overhead | `padding_bytes`, `padding_pct` | `100 × (padded_bytes − logical_bytes) / logical_bytes`. Extra storage can exceed 100% of logical size. |
| *Pool name* · live | `live_by_pool` | Tracked bytes in the named pool at `tracy_ns`. Parse the CSV cell as a JSON object keyed by pool name. |
| Tracked live bytes | `live_bytes` | Sum of live bytes across recorded pools at the call. Group `peak_live_bytes` is the largest sampled total. `run_peak_bytes` gives each pool's full-run peak, including changes between calls. Peaks may occur at different times. |

### Op path

`op_path.csv` and `report.json` → `op_path[]` describe **Model** scope for
the exported selection, independent of pane zoom, scope and stage visibility.
Each block gives its `row`, `stage`, `title`, `detail`, ordered `event_ids`
and `calls` (the number of those IDs). `start` is the zero-based position
in the view and `width` is the span in CPU calls or device dispatches.

| View (`mode`) | Reading the blocks |
|---|---|
| Layered graph (`layered`) | One column per call, grouped by step and pass, then layer and source markers. `width` covers the descendants even when the card is drawn narrower. |
| Flame graph (`flame`) | Same grouping. Each kernel gets `1 / kernel count` of its dispatch column, with fractional `start` offsets. |
| Execution timeline (`timeline`) | One column per filtered call in recording order. Adjacent calls with the same ancestry share a block. Join to `operations.number` for the original one-based position. |

The Model row uses the experiment name. Pass labels use `step` and `phase`
when available. Shared layers use one combined label. Generated and unresolved
calls stay separate from attributed layers. Missing compiler and kernel stages
are omitted; unmatched runtime calls show an index or `Unresolved`.
Counts repeat across stages and views. Widths do not measure duration.

### Chip / NoC arrows and heat

Operation filters select dispatches. Both JSON and CSV retain all commands
on both NoCs, including hidden metrics, regardless of map selection.
The pinned link history shows `links[].bytes`; the timeline divides by
`noc_ticks`. Unused links contribute zero with valid timing. Missing traffic
or timing leaves the rate unavailable.

The [Blackhole routing model](https://github.com/tenstorrent/tt-isa-documentation/blob/main/BlackholeA0/NoC/RoutingPaths.md)
goes east then south on NoC 0 and north then west on NoC 1. A wraparound
counts as one hop. Multicast uses the union of paths; the trace omits the
broadcast axis. Payload excludes headers, read requests and acknowledgements.

**Arrows** uses Data volume (default), Transport cost or Link pressure.
**Heat** uses Link pressure (default), Shared flows, DRAM traffic, Transport
cost or Off. Missing timing temporarily switches pressure heat to Shared
flows. Pressure values stay unavailable in the inspector and exports.

**Flow summary** groups each event by `noc`, payload `source` and `destinations`
in physical XY coordinates. `direction` is Read, Write or Read/write. `commands`
counts commands; `bytes` sums injected payload once per command. `route_hops`
counts distinct links once per flow (zero for local copies, unavailable for
unresolved endpoints). Animation shows direction and branching only.

| Link and endpoint pair metrics | Fields | Units and calculation |
|---|---|---|
| Uniform (export only) | `uniform` | Constant 1, independent of load. |
| Data volume | `bytes` | Payload B crossing this directed hop or delivered to this receiver. A multicast prefix carries one copy per command. |
| Flow rate | `bytes_per_tick` | `bytes / noc_ticks` in B/tick, averaged over the dispatch even when inspecting one command. |
| Transfer count | `commands` | Number of contributing payload commands, including repeats. |
| Distinct flows | `flows` | Count of distinct (payload source, receiver set) combinations on a directed hop of one NoC. |
| Shared flows | `shared_flows`, `shared` | `flows` when two or more flows share the hop, otherwise zero. `shared` flags a positive count. |
| Source count / Destination count | `sources`, `destinations` | Distinct physical senders or receivers using the hop. A multicast branch counts only receivers reached through it. |
| Data distance | `distance_hops` | Average end-to-end route length in hops, weighted by command bytes. For a shared multicast prefix, first average distances to receivers reached through it. Pair rows use the distance to that receiver. Zero total bytes leaves the average unavailable. |
| Transport cost | `byte_hops` | Sum of payload B × distinct hops in each contributing command's entire route. Pair rows use just the path to that receiver. |
| Link pressure | `pressure_pct`, `link_capacity_bpt` | `100 × bytes_per_tick / link_capacity_bpt` in %. Values may exceed 100%. Incomplete timing leaves both rate and pressure unavailable. |

For endpoint pairs, flow, source and destination counts and pressure use the
maximum on any hop of that pair's route. Those metrics are unavailable for
a local copy, which traverses zero hops. Unresolved routes have no link or
pair rows. In `transfers`, `distance_hops` is the mean over receivers,
`route_hops` counts the union of their paths, and `byte_hops` is `bytes ×
route_hops`. All three are unavailable for unresolved routes. **Sum transport
cost over transfers** to avoid counting a command again on each link or branch.

| Tile metrics | `tiles` fields | Units and calculation |
|---|---|---|
| Data sent / Data received | `injected_bytes`, `received_bytes` | Payload B injected once per command or delivered once per receiver. Each known endpoint contributes even when the other is unknown. |
| Endpoint I/O | `io_bytes` | Sent plus received B. Dense **Direct connections** maps show this value in KiB. |
| Router transit | `transit_bytes` | Forwarded B summed over outgoing hops, excluding injection at the original source. Multicast branches can forward multiple copies. |
| DRAM traffic | `dram_bytes` | Endpoint I/O in B at this DRAM tile, unavailable on other tiles. |
| Core activity | `active` | 1 for a Tensix core with recorded RISC activity, 0 for other Tensix cores. Unavailable without activity records or on other tile types. |
| Core L1 | `l1_bytes` | Live allocation B at `tracy_ns` for explicitly located L1 records (`device`, `core_x`, `core_y` in `traces/allocations.csv`). Unavailable without core locations or a timestamp. Ordinary device-wide pool data cannot provide this metric. |

`peak_link` and `peak_pair` are objects keyed by metric with the maximum
outgoing value at a tile, or `null` without a known sample. Link heat spreads
from each lane, endpoint heat from each source's `peak_pair`, and tile heat
from tile centres. Nearby colours interpolate the strongest contribution.
Hover and exports use the original values. Arrow widths and heat intensities
scale with `value / maximum`, capped at 1 for display. Maxima use complete
dispatches matching the operation filters, so stepping through transfers
keeps the scale stable.

The default capacity assumes **60.9 B/tick** per directed link using the
[TT-NPE Blackhole model](https://github.com/tenstorrent/tt-npe/blob/main/tt_npe/data/device/models/blackhole.yaml)
as a reference. Set `--link-capacity` consistently when viewing and exporting.
Sharing and pressure can identify placement candidates. Confirm contention
with independent timing or hardware counters; queue depth and stalls are
absent from these captures.

#### Comparing NoC 0 and NoC 1

The **peak pressure** gauges use `noc0_peak_pressure_pct` and
`noc1_peak_pressure_pct` in `operations.csv` and `report.json` → `operations[]`.
Each is the maximum modeled `pressure_pct` on a directed link of that
network. The bars end at 100%; labels and exports retain higher values.
The gauges reflect the current commands across all their links, including
when **Shared routes** hides unshared paths. The adjacent B/tick values
measure total injected payload per network.

**Dual NoC** uses one scale for both networks. Cyan identifies NoC 0, purple
identifies NoC 1 and white indicates high values on both. Link heat follows
individual lanes in `links`; each fabric's field spreads independently.
Overlap can result from interpolation or traffic at different times.
**NoC imbalance** subtracts NoC 1 from NoC 0 at each coordinate before
scaling or smoothing. Positive differences are cyan, negative differences
purple and zero is dark. Equal peaks can mean two busy networks or two
idle ones. Check Dual NoC to distinguish them.

In `tiles.csv` and `report.json` → `tiles[]`, the following objects store
each metric as `[NoC 0, NoC 1, difference]`, even in Combined mode. Parse
the CSV cells as JSON. Units follow the tables above; pressure differences
are in percentage points (pp).

| Field | Samples compared at each coordinate |
|---|---|
| `noc_link` | Maximum outgoing directed-hop value per network, separately for each metric. This supplies router hover values and imbalance in **Physical routes**. |
| `noc_pair` | Maximum outgoing endpoint-pair value per network at the source. |
| `noc_tile` | Per-network Data sent, Data received, Endpoint I/O, Router transit and DRAM traffic. Core activity and L1 allocations have no fabric attribution. |

With recorded traffic, a network with no outgoing demand contributes zero.
Missing timing leaves rates and pressure unavailable on both networks.
Distance requires a payload on that network; DRAM traffic requires a DRAM
tile. A missing input leaves the difference unavailable. Comparison pressure
heat uses 100% capacity. Other comparison heat uses the largest individual
network sample for both modes, including the magnitude of differences.

### Timeline Performance pane

The pane on the right summarizes all calls matching the step, pass, layer and
search filters. Scrubbing, changing axes or hiding charts leaves the totals
unchanged. The header shows `calls` and, when filtered, `run_calls`. Hover
over a value to check how many calls contributed. `*` marks partial coverage;
`—` means no usable measurements or a zero denominator.

Use `totals.csv` or `report.json` → `totals` for the unrounded values.
Each ratio divides sums over calls with both inputs, so a ratio can cover
fewer calls than either displayed total.

| Metric | Value / coverage fields | Calculation |
|---|---|---|
| Total cycles | `cycles` / `timed_calls` | Sum of complete simulated dispatch spans in cycles. Gaps are excluded and overlapping spans count separately. |
| Compute | `ops` / `compute_calls` | Sum of estimated logical operations, displayed in Op or MOp (one million Op). |
| Data moved | `payload_bytes` / `traffic_calls` | Sum of recorded NoC read and write payloads in bytes, counting multicast once per command. |
| Ops / byte | `ops_per_byte` / `intensity_calls` | Logical operations per recorded NoC payload byte. |
| Ops / cycle | `ops_per_cycle` / `throughput_calls` | Logical operations per simulated dispatch cycle. |
| Core utilization | `core_pct` / `core_calls` | `100 × sum(active_cores) / sum(total_cores)` across calls with recorded Tensix activity. Each core counts once per call regardless of active time. |
| Padding overhead | `padding_pct` / `tensor_calls` | `100 × sum(padding_bytes) / sum(logical_bytes)` across calls with tensor sizes. |
| Host time (CPU) | `host_ns` / `host_calls` | Sum of CPU call durations in ns, displayed in ns or ms. |
| Logical I/O (CPU) | `logical_bytes` / `tensor_calls` | Sum of logical input and output sizes in bytes, including views. |

CPU runs show Host time, Compute and Logical I/O. Byte totals use binary
units (KiB, MiB, GiB) in the viewer.

### Timing and link filters

**Timing:** `host_ns` measures CPU call time. `phases.csv` → `whole_phase_host_ns`
includes the entire synchronized pass. Simulator host time can include compilation
and instrumentation. NoC rates use the BRISC/NCRISC `noc_ticks` window, which
can differ from dispatch cycles. `estimated_gb_s` is `bytes_per_tick × clock_mhz / 1000`
in decimal GB/s. Hardware bandwidth requires separate measurement.

**Pinned links:** Rates include reads and writes across all flows. Summing
hop bytes overstates injected payload because a command can cross several links.

## Compare an optimization

Open the candidate, right-click the trace title and choose **Compare operations**.
Select a baseline run or browse to its directory. The same step, pass, layer and search
filters apply to both captures. Clear the checkbox to compare entire runs.
Check the warnings, numerical results and **Settings** tab before interpreting
the differences. The **Operations** tab groups calls by layer, phase and
operation, so a fused or missing group can appear on only one side.

**Export comparison** writes `comparison.json`, `metrics.csv`, `groups.csv`
and `settings.csv` in a separate ZIP. Each metric row gives `baseline`,
`candidate`, `unit`, `delta` (candidate minus baseline) and `delta_unit`
(percentage points for percentages). `baseline_covered` and `candidate_covered`
count contributing calls out of `baseline_calls` and `candidate_calls`.
Missing measurements leave blank CSV cells and JSON `null`; either missing
value leaves the delta unavailable.

Totals use the Performance pane calculations. Additional NoC rows take the
maximum across selected calls: `pressure_pct` (%) and `shared_flows` (flows)
over directed links, `distance_hops` (hops) and `byte_hops` (B·hops) over
endpoint pairs, and `dram_bytes` and `l1_bytes` (B) over individual tiles.
Coverage counts calls with a known sample. Both captures use the viewer's
link capacity. These are peaks across whole dispatches regardless of map
styling or selected transfers.

Match `fixture_sha256`, model, size, batch, steps, precision, mode, backward
path, runtime, instrumentation and filters. Document intentional changes.
Join groups across runs by layer, phase and operation. Report both IDs,
checks, coverage, values and units. Keep simulator and hardware results separate.
