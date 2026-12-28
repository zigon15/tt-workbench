# Commit guidelines

- Avoid automatically committing after each user request.
- Group related work across multiple requests into a single commit.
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

# Documentation

- Keep all documentation concise and current. Give each topic one home;
  link to it instead of repeating instructions, flag lists or results.
- Skip routine usage covered by CLI help or UI tooltips. Focus on architecture,
  setup, technical decisions, limitations and reproducibility.
- Keep plans, phase breakdowns, priorities and next steps in `docs/roadmaps/`.
  Update [next steps](docs/roadmaps/next_steps.md) as priorities change.
  Keep plans out of patch READMEs, usage guides and results summaries.
  Patch docs cover behaviour, dependencies, verification and limitations.
- In each program README, explain its purpose, output, main steps and
  prerequisites, then give a minimal working example.
- Edit existing guidance in place. Remove obsolete plans and walkthroughs.
  Keep reproducible evidence, limitations, safety rules and compatibility
  notes. Check links and examples when moving or removing sections.

# Model profiling

## Performance changes require approval

- Before implementing each optimisation, explain the issue to the user and
  present the proposed fix. Do this before drafting a patch, changing code
  or changing compiler defaults. Read-only investigation can proceed first.
- Show the available evidence (cycles, dispatches and compiler IR), identify
  the affected stack layer and explain how the fix should help. Distinguish
  estimates from measurements and flag unknowns. Cover accuracy, gradients,
  memory and compatibility risks, then describe the matched verification.
- Wait for explicit user approval of the proposed change. If the approach
  changes materially, explain the revision and get approval before proceeding.
  Existing approval requirements for broader benchmark runs still apply.
- Report measured improvements and regressions as results arrive, then
  summarise the cumulative effect against the original baseline.

## Benchmark investigations

- Use the [benchmark tiers](benchmarks/README.md#benchmark-tiers) to limit
  TT-Sim time. Run **Focus** (default) for most performance iterations. Each
  training capture includes forward and native backward. Request separate
  inference only when relevant. Test new patches on ResNet-18 first as below.
- After evaluating a group of related changes, run **Tune** on the strongest
  passing candidates. Reserve **Full** for a milestone after several iterations
  to verify accumulated changes on both frontends. Follow the approval rules
  below. Compare each frontend against its own matched control.
- Use one compiler configuration across all models in each trial. Never
  select benchmark defaults by model identity, input size or per-model winner.
  Test shared settings in both modes where supported. Keep shape-specific
  diagnostics separate and report regressions alongside aggregate gains.
- Preview with `tt-profile benchmark validate` and the intended flags. Use
  `benchmark run` with the same selection and `--background` for long runs.
  Batch independent trials within the worker and RAM limits. Avoid adding
  captures just to fill worker slots. Review `benchmark report ID`.
- Match TT-XLA execution modes. New benchmarks use Performance (`default`);
  use Diagnostics (`metadata`) for source attribution and comparisons with
  the original Focus baseline. Preserve saved modes when rerunning captures.
- Use [benchmark campaigns](docs/campaigns.md) for multi-stage investigations.
  Keep model definitions in `models/`, campaigns in `benchmarks/campaigns/`
  and reusable suite presets in `benchmarks/presets/`. Reference presets
  relative to the campaign file. Treat `benchmarks/archive/` as historical.
  Validate with `tt-profile campaign validate FILE` before launching. Run
  long campaigns with `tt-profile campaign run FILE --background`.
- Use `tt-profile sweep` for trial matrices, `leaderboard` for rankings and
  presets, `analyse` for compiler evidence and bottlenecks, `archive` for
  [retention](#run-retention) and Trace Explorer for interactive analysis.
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

## Compiler capability discovery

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
- Link to settings, patches and reproducible experiments for details.

## Screening and confirmation

- Follow [screening and confirmation](docs/campaigns.md#screening-and-confirmation)
  for TT-Sim inference. Use `tt-profile suite --screen`, then `--confirm SUITE_ID`
  with parallel workers for device cycles. Keep strict checks and the RAM budget.
  Use `--workers 1` for isolated verification, host timings and heavy training.
  Match instrumentation, step counts and workers. Verify unpatched references
  separately from patches.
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
- [Adaptive workers](docs/campaigns.md#worker-memory) are opt-in.
  Match the mode, RAM target and worker cap for comparisons. Review actual
  concurrency, swap and pressure events in `resources.csv`. Adaptive
  admission does not authorise a permanent reservation change.

## Correctness, performance and precision patches

- Follow the [patch categories and paths](patches/README.md). Keep experiments
  out of installed TT checkouts. Keep unvalidated fixes and their tests in
  `patches/candidates/`. Validate discarded rounding as a correctness issue
  independently of alternative arithmetic or accumulation orders.
  Keep native arithmetic as the default and precision patches opt-in even
  after validation. Never relax checks or change the reference to qualify a result.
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
- Run a baseline suite with `--no-patches`, then reuse its configuration for
  a [separate patched suite](patches/README.md#isolated-builds)
  with the selected sets in dependency order.
- Keep base revisions, model code, inputs, seeds, precision, compiler settings,
  instrumentation, workers, step counts and numerical limits matched. Check
  fixture hashes, applied patch hashes, build IDs and any source-change flags.
- Report performance alongside CPU BF16 checks, fallbacks and, for training,
  parameter-gradient quality. Preserve native backward and strict tolerances.
  Report failures and missing measurements. Use one worker for host timings.
- Keep candidate fixes opt-in until they have regression tests and have
  passed matched validation on affected workloads. Promote the tested fix
  and its tests together into `patches/fixes/`. Remove the candidate copy,
  preserve snapshots and baselines, and verify the new standard build.

## Run retention

- Before large sweeps, after each benchmark campaign and when disk space is
  low, review `uv run tt-profile archive --superseded --dry-run`. Archive
  results to keep them in Trace Explorer. Do not delete whole runs for
  routine cleanup.
- Archive older runs when a newer, fully timed, matching capture passes the
  same checks without fallbacks and improves median device span by at least
  5%. Normally keep seven days of full traces. Inspect the suggested pairs
  first; pass `--keep ID` for additional protected runs or archive specific
  variants with `--models`. Use `--yes` only after reviewing the selection.
- Keep the original controls, pinned or referenced baselines, newest and
  fastest passing results per workload, and diagnostic or unresolved failure
  cases. Preserve unpatched references independently of patched candidates.
  Leave active runs alone. Report the IDs archived and actual space freed.
- Archiving verifies `reports/measurements.zip` and records its SHA-256 before
  **permanently removing raw profiles, output tensors and redundant generated
  files**. IDs, fixtures, patch snapshots, checks, history, trace inspection
  and exports remain available. Replay and raw tensor comparisons require
  the discarded files.

## Chart changes

When changing Trace Explorer charts, include every plotted metric and series
in both JSON and CSV performance exports, even when hidden. Test chart and
export values against the same full and filtered runs. Update the
[measurement limits](docs/campaigns.md#measurement-limits) when definitions,
units, calculations or missing-data behaviour change. Keep the
[projects README](projects/README.md#trace-explorer) in sync.
