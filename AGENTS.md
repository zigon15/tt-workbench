# Commit guidelines

- Prefer one commit per completed feature, fix or investigation milestone.
  Include related tests, documentation, configuration and `AGENTS.md` updates.
- Avoid separate commits for intermediate steps, minor corrections, formatting
  or documentation follow-ups within the same task. Split changes when they
  are independently useful or reversible.
- Commit before benchmark captures when needed for reproducible source
  fingerprints. Preserve commits referenced by saved captures.
- Before committing, check whether the changes belong with an existing
  unpushed commit. Get explicit user approval before amending or squashing
  commits, or rewriting history that is pushed or shared with another worktree.
- Use `<type>(<scope>): <summary>` or `<type>: <summary>`.
- Choose `feat`, `fix`, `refactor`, `build`, `test`, `doc`, or `chore`.
- Keep summaries brief, lowercase and imperative. Omit trailing punctuation.
- Examples: `doc: add capture guide`, `feat(profile): support inference`.

# README guidelines

Keep README files concise. For each program, explain:

- **What it does:** Describe its purpose and what it produces.
- **How it works:** Summarize the main steps at a high level.
- **How to use it:** List any prerequisites and give a minimal example command.

# Model profiling

Read only as needed: [Capture and export a model profile](docs/profile-capture.md) · [Interpret a profile and compare optimizations](docs/profile-analysis.md).

### Benchmark investigations

- Use [benchmark campaigns](docs/campaigns.md) for multi-stage investigations.
  Keep model definitions in `models/`, campaigns in `benchmarks/campaigns/`
  and reusable suite presets in `benchmarks/presets/`. Reference presets
  relative to the campaign file. Treat `benchmarks/archive/` as historical.
  Validate with `tt-profile campaign validate FILE` before launching. Run
  long campaigns with `tt-profile campaign run FILE --background`. Use `campaign status`,
  `watch`, `pause`, `resume`, `cancel` and `export` to manage them.
- Use `tt-profile sweep` to preview and save trial matrices.
  Use `tt-profile leaderboard` to rank comparable results and select presets,
  `tt-profile analyse` to inspect compiler evidence and bottlenecks, and
  `tt-profile archive` for [retention](#run-retention). Use Trace Explorer
  for interactive monitoring, comparison and analysis.
- Use individual runs and suites for isolated experiments, debugging and
  verification. Do not create or reuse custom scripts or ad hoc commands to
  orchestrate benchmarks or analyse results that Workbench already handles.

### Missing functionality

- If Workbench cannot perform a required step, explain what's missing, why it
  matters and how it could fit into the CLI and Trace Explorer.
- Ask the user to choose between **adding native support** (recommended,
  with tests and documentation) and **approving a temporary custom script**
  for this investigation. Wait for explicit approval before implementing
  either option. This also applies to inline scripts and one-off workarounds.
- Document the purpose, scope and limitations of any approved exception.
  Approval applies only to that investigation. Preserve correctness checks,
  provenance, resource limits and the approval rules for optional patches.

### Compiler capability discovery

- Before implementing an optimization, check the pinned TT-XLA, TT-MLIR,
  TT-NN and TT-Metal sources for equivalent passes, kernels and settings.
  Trace defaults and overrides from the frontend to the generated code.
  Prefer exposing a working compiler option to duplicating its implementation.
- Establish the fastest correct unpatched configuration tested per workload.
  Compare combinations at matched precision and verify the selected settings
  in compiler IR and device dispatches. Retain historical baselines.
- Always report what the compiler already does, what else it can enable,
  which options are inaccessible or incompatible, and what still needs custom
  implementation. Separate measurements from estimates and hypotheses.

### Optimisation overview

- Read [Optimisation overview](docs/optimisations.md) before proposing new
  work. Update it when a technique is discovered, implemented, measured,
  rejected, superseded or promoted. Edit between captures to avoid changing
  their source fingerprints.
- Separate native compiler settings from Workbench changes. Identify the
  stack layer, flag or patch, purpose, validation status and limitations.
  Note when a native capability replaces a custom patch.
- Update the comparison table from completed, matched runs. Name the model,
  mode, input, precision, metric, units and baseline. Report numerical checks,
  fallbacks, training gradient quality, failures and regressions. Mark missing
  measurements explicitly and keep estimates separate.
- Keep the overview concise. Link to settings, patches and reproducible
  experiments for details. Refresh the next checks as evidence changes.

### Screening and confirmation

- Use `tt-profile suite --screen` for TT-Sim inference searches. It requests
  six workers, one warm-up and one measured step with device timing and no
  detailed NoC capture. Repeat `--compiler-sweep` for independent searches
  using the same preset and stack. Keep strict checks and the RAM budget.
- Use `tt-profile suite --confirm SUITE_ID` for the three fastest eligible
  variants per workload and sweep plus a passing control. This requests six
  workers for full traces with one warm-up and three measured steps. Keep
  parallel confirmation for device cycles. Use `--workers 1` for isolated
  reference verification, comparable host timings and heavy
  training. Match instrumentation, step counts and worker settings. Verify
  unpatched references separately from patches.
- Worker deadlines are optional. Inspect stage, log activity and peak host
  RSS before cancelling a quiet worker. Review [retention](#run-retention)
  after each sweep.
- Whenever reviewing runs, compare each capture's peak host RSS with its
  recorded RAM reservation (`tt-profile compilation ID --json`). Flag overruns
  and missing measurements. Compare like workloads, including input size,
  precision, training mode, compiler settings and instrumentation. Check
  completed captures across repeats; a cancelled run may miss the peak.
- If a reservation looks too conservative, report the observed maximum,
  proposed reservation, safety margin and expected effect on concurrency.
  **Get explicit user approval before reducing any RAM reservation.** Keep
  the system safety margin and exclusive training rules in place.
- [Adaptive workers](docs/profile-capture.md#adaptive-workers) are opt-in.
  Match the mode, RAM target and worker cap for comparisons. Review actual
  concurrency, swap and pressure events in `resources.csv`. Adaptive
  admission does not authorise a permanent reservation change.

### Correctness, performance and precision patches

- Classify changes by purpose. Put validated correctness fixes in
  `patches/fixes/<repo>/NN-description.patch`. Bootstrap applies every fix in
  order to the pinned sources for the **standard build**. `--no-patches` keeps
  these fixes and clears all three optional categories.
- Keep unvalidated correctness fixes and their regression tests in
  `patches/candidates/<set>/<repo>/NN-description.patch`. Select with
  `--candidate <set>`. A compiler transformation that discards a required
  rounding step is a correctness issue. Validate it independently.
- Keep alternative arithmetic and accumulation orders for closer numerical
  agreement in `patches/precision/<set>/<repo>/NN-description.patch`.
  Select with `--precision-patch <set>`. Keep precision patches opt-in,
  including after successful validation. Keep native arithmetic as the
  default. Never relax checks or change the reference to qualify a result.
- Before recommending a precision patch, compare numerical accuracy and
  performance with and without it using matched captures. Include gradient
  quality, device span, timing coverage, memory and fallbacks. Distinguish
  agreement on one backward pass from training convergence. Mark missing
  measurements and avoid inferring device cost from compilation time.
- All optional categories share one isolated **patched build** per suite.
  Use unique set names across categories. Preserve application order,
  archived snapshots, patch hashes and build identities when moving sets.
  When splitting a set, select its parts explicitly in new campaigns and
  keep the original manifest and bytes for pinned reruns.
- Document the failure, affected revisions, reproducer, regression coverage,
  validation results, limitations, removal criteria and any existing upstream
  references in the [fix guide](patches/fixes/README.md). Review fixes on
  each upstream update. Do not open GitHub issues, PRs or submit upstream
  changes without explicit user approval.
- Test each patch or patch combination on ResNet-18 first, using the input
  sizes and inference or training modes relevant to the change.
- If the ResNet-18 results show a speedup, summarize the measured gains,
  correctness checks and trade-offs. Ask the user whether to test the
  promising patches on all benchmark models. Wait for explicit approval
  before launching the full suite.
- Put each performance experiment in `patches/performance/<set>/<repo>/NN-description.patch`.
  Use the [suite runner](docs/profile-capture.md#test-optional-patches) to
  apply it. Keep experimental edits out of the installed TT checkouts.
- Run a baseline suite with no optional patches, then reuse its configuration
  for a separate patched suite. Repeat `--candidate <set>`, `--patch <set>`
  and `--precision-patch <set>` in dependency order. Every model and variant
  in the suite shares the selection.
- Keep base revisions, model code, inputs, seeds, precision, compiler settings,
  instrumentation, workers, step counts and numerical limits matched. Check
  fixture hashes, applied patch hashes, build IDs and any source-change flags.
- Report performance alongside CPU BF16 checks, fallbacks and, for training,
  parameter-gradient quality. Preserve native backward and strict tolerances.
  Report failures and missing measurements. Use one worker for host timings.
- Keep candidate fixes opt-in until they have regression tests and have
  passed matched validation on affected workloads. Promote the tested fix
  and its tests together into `patches/fixes/`. Remove the candidate copy, preserve saved patch
  snapshots and historical baselines, and verify the new standard build.

### Run retention

- Before large sweeps, after each benchmark campaign and when disk space is
  low, review `uv run tt-profile archive --superseded --dry-run`. Use
  [Archive](docs/profile-capture.md#archive-saved-runs) to keep results in
  Trace Explorer. Do not delete whole runs for routine cleanup.
- Archive older runs when a newer, fully timed, matching capture passes the
  same checks without fallbacks and improves median device span by at least
  5%. Normally keep seven days of full traces. Inspect the suggested pairs
  first; pass `--keep ID` for additional protected runs or archive specific
  variants with `--models`. Use `--yes` only after reviewing the selection.
- Keep the original controls, pinned or referenced baselines, newest and
  fastest passing results per workload, and diagnostic or unresolved failure
  cases. Preserve unpatched references independently of patched candidates.
  Leave active runs alone. Report the IDs archived and actual space freed.

### Chart changes

When changing Trace Explorer charts, include every plotted metric and series
in both JSON and CSV performance exports, even when hidden. Test chart and
export values against the same full and filtered runs. Update the
[metric guide](docs/profile-analysis.md#metric-meanings) with chart names,
fields, units, calculations and missing-data behavior, and keep the
[projects README](projects/README.md#trace-explorer) in sync.
