# Interpret a Trace Explorer profile

For a saved run directory, see [capture and export](profile-capture.md).
For an exported ZIP, start with `summary.md` for coverage and ranked groups.
Read individual CSVs for targeted questions. `report.json` includes every
transfer and can be large.

## Check scope and correctness first

In `report.json`, check `format_version` (currently `1`), `run_id`,
`manifest.status`, `manifest.numeric_pass` and `checks`. Execution can
complete with failed numerical checks. Report affected tensors, steps,
phases, maximum absolute error and relative L2 error where available.

Compare `totals.calls` with `run_calls` to identify a subset. Totals sum
known measurements. Check `timed_calls`, `host_calls`, `compute_calls`,
`traffic_calls` and `tensor_calls` against `calls` before comparing groups.
JSON `null` and blank CSV cells mean unavailable. Zero is a measured or
estimated value. For example, a layout conversion can have zero logical
operations while consuming cycles and moving data.

## Version 1 archive

| File | Contents and relationships |
|---|---|
| `summary.md` | Ranked groups, observations and interpretation notes for the selection. |
| `report.json` | Manifest, checks, totals, observations, data flow, CSV-equivalent arrays, pool peaks and available topology and NoC summaries. |
| `totals.csv` | One row with `run_calls` and every field in `report.json` → `totals`, including the timeline's Performance values and coverage counts. |
| `operations.csv` | One CPU call or device dispatch per row in execution order. `number` is the one-based viewer position in the full run; `step` is zero-based. |
| `steps.csv`, `phases.csv` | Totals by step and by `(step, phase)`. `whole_phase_host_ns` covers the entire pass even when filtering calls. |
| `layers.csv`, `by_operation.csv`, `hotspots.csv` | Totals by layer, operation, or `(layer, phase, operation)`. Multiple associated layers share a combined label. |
| `kernels.csv` | Kernel kind, name, source and statistics of enclosing dispatches. One dispatch can appear in several kernel groups. Never sum these rows as independent kernel timings. |
| `dataflow.json` | Selected events and runtime records, event-to-node associations, graph nodes and inputs, lowering sites and per-file IR dependencies. Graph definitions retain whole-run context. |
| `tensors.csv` | Input/output labels, dtype, logical and padded shapes, placement and byte counts per event. |
| `transfers.csv` | One recorded NoC payload command per row: timestamp, fabric, issuer, processor, source, destinations, bytes and available addresses. |
| `links.csv` | Modeled directed hops by event, NoC, `from` and `to`, with payload, rate, command count and distinct flows. |
| `memory.csv` | Buffer lifetimes by pool and address. Filtered exports include buffers live at selected timestamps. Pool peaks cover the whole run. |

Join within one run using `event_id`. Group rows contain `event_ids`;
parse these and other array/object CSV cells as JSON. For example, to
investigate a costly group:

1. Find its `event_ids` in `hotspots.csv`. Look up those calls in
   `operations.csv` and inspect their shapes in `tensors.csv`.
2. In `dataflow.json`, match `event_id` to `events[].id` and
   `associations[].event_id`. Follow `node_id` into `nodes`
   and its `inputs`. IR parent keys are local to each file. Shared markers
   can have multiple origins; preserve unresolved attribution.
3. For device traffic, use `event_id` in `transfers.csv` and `links.csv`.
   When joining raw captures use `(device, dispatch_id)` together. For live
   memory, match the call's `tracy_ns` to `alloc_ns <= tracy_ns < free_ns`;
   a negative `free_ns` means no recorded free.

## Metric meanings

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
| NoCs · payload rate | `noc0_bytes`, `noc1_bytes`, `noc_ticks`, `bytes_per_tick` | Divide each network's bytes by `noc_ticks` for the stacked B/tick values. `bytes_per_tick` is the total. JSON also stores each rate in `noc[].networks[0 or 1].bytes_per_tick`, joined by `event_id`. |
| Busiest link | `busiest_link_bpt`, `shared_links` | Highest modeled directed-hop B/tick. `shared_links` counts hops used by multiple flows. Shared routes alone cannot establish simultaneous traffic or stalls. |
| Pinned link | `links.csv` or `links[]` → `bytes_per_tick` | Select the `device`, `noc`, `from` and `to` for a directed hop. Match each call by `event_id`. With valid NoC timing, an unused hop on that device contributes zero. |
| Core utilization | `active_cores`, `total_cores`, `core_pct` | `100 × active_cores / total_cores` measures Tensix participation. Math-unit occupancy remains unknown. Partial traces can undercount cores. |
| Logical tensor bytes | `logical_bytes` | Input and output sizes from logical shapes, including views. Repeated references can count the same storage multiple times. |
| Padded tensor bytes | `padded_bytes` | Input and output sizes using padded shapes, in bytes. |
| Padding overhead | `padding_bytes`, `padding_pct` | `100 × (padded_bytes − logical_bytes) / logical_bytes`. Extra storage can exceed 100% of logical size. |
| *Pool name* · live | `live_by_pool` | Tracked bytes in the named pool at `tracy_ns`. Parse the CSV cell as a JSON object keyed by pool name. |
| Tracked live bytes | `live_bytes` | Sum of live bytes across recorded pools at the call. Group `peak_live_bytes` is the largest sampled total. `run_peak_bytes` gives each pool's full-run peak, including changes between calls. Peaks may occur at different times. |

### Timeline Performance box

The box on the right summarizes all calls matching the step, pass, layer and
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

**Link filters:** `links.csv` combines reads and writes. The viewer's read-only
or write-only pin uses just that direction. To reproduce it, filter
`transfers.csv` by command `kind`, apply the [routing model](reference.md#chip-noc-traffic-and-data-sources)
and divide the selected hop's bytes by `noc_ticks`. Hop bytes count each
traversed link; summing them would overstate injected payload.

## Compare an optimization

Open the candidate and choose **New profile ▾ → Compare with…**. Select a
baseline run or browse to its directory. The same step, pass, layer and search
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

Rank groups by cycles and payload, then inspect the largest contributors.
Use `observations` as leads. For example, repeated zero-op calls with high
payload warrant checking layouts and adjacent consumers for avoidable copies.

Reprofile the candidate using the same CPU fixture. Check `fixture_sha256`,
model, size, steps, precision, training mode, backward path, TT runtime,
instrumentation and filters. Record intentional differences. Match groups
by layer, phase and operation across runs; event IDs are local to a capture.
Report both run IDs, numerical checks, coverage, before/after values and
units. Flag missing measurements and distinguish simulator results from
hardware measurements.
