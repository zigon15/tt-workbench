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

# Development and snapshots

- Use `main/` for Workbench, Explorer, compiler patches and [notes](notes.md).
  Optional [sibling worktrees](docs/setup.md#grouped-worktrees) are for independent
  development. Keep candidate fixes opt-in pending the [decision](#patch-decisions).
- Use [snapshots](docs/campaigns.md#isolated-execution) for TT execution.
  Use `--experiment` for investigations and their controls (`output/experiments/`).
  Review all local files before `--allow-dirty`; the archive includes untracked
  non-ignored files. Use committed snapshots for official milestones and
  any necessary standard-build checks (`output/runs/`).
- Always pass `--purpose` on new `tt-profile run` and `tt-profile suite`
  commands, including presets, screens and confirmations. Use `performance`
  for timed milestones, `verification` for fix checks, `experiment` for
  trials and `diagnostic` for probes. Benchmark tiers set their own purpose.
  Omit the flag on `--retry` and `--rerun` to inherit the original purpose.
- Verify the snapshot ID and destination. Once frozen, development may continue
  in `main`. Never edit snapshots, installed upstream sources or managed environments.
  Preserve capture and campaign pins. Use Workbench's stack locks and private patched builds.
- For compilation, use all available logical CPUs minus two, with a minimum
  of one job (`JOBS=$(nproc --ignore=2)`). Set `JOBS` on builds and on
  commands that may rebuild a stack. Keep benchmark worker counts and RAM
  reservations separate. To change parallelism mid-build, stop Ninja cleanly
  and resume the same snapshot and build directory without cleaning.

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

## Patch documentation

- Keep [the patch index](patches/README.md) for selection and build rules.
  Maintain separate READMEs for [custom performance patches](patches/performance/README.md),
  [standard bug fixes](patches/fixes/README.md), [candidate fixes](patches/candidates/README.md)
  and [precision patches](patches/precision/README.md). Update the relevant
  guides when adding, measuring, superseding, promoting or removing a patch.
- Keep category READMEs as short linked indexes. Give each fix one named
  `<set>/README.md` covering all affected repositories. Keep patches in
  `<set>/<repo>/` and standalone regressions in `<set>/<repo>/tests/`.
  Preserve `repo/filename.patch` manifest IDs across promotion. Keep
  historical aliases needed for replay in the central index. Omit former
  names from individual guides.
- Start with purpose, status, component and stack. Use **Problem** to explain
  the trigger, cause and symptom; **Solution** for the mechanism, dependencies
  and unaffected paths. Explain complex changes with a worked example,
  table or diagram for readers new to the investigation.
- Separate **Performance** from **Validation**. Link source, tests, controls,
  strict numerical results, gradient checks and capture IDs. Include
  **Limitations** and **Upstream status** where applicable, with removal
  criteria for standard fixes. Keep native
  options and overall comparisons in the [optimisation overview](docs/optimisations.md).
- Report measured performance for the configuration actually tested. Link
  each patch to shared results when tested together. Give the workload, mode,
  input, precision, metric and matched baseline for measured gains, unchanged
  results and regressions. Prefer before/after tables with cycles, dispatches,
  timing coverage and memory. Label combinations and identify the other changes.
  Mark invalid comparisons explicitly. For unmeasured costs estimate risk
  (negligible, low, moderate, high or unknown) and explain the likely impact
  on compute, L1, bandwidth, NoC, dispatches, parallelism or compilation.
  Never invent percentages or infer a speedup from correctness.
- After [approval](#patch-decisions), move the whole retired set to the
  [archive](patches/archive/README.md) at `patches/archive/<category>/<set>/`
  with its original name and unchanged patch bytes. Keep tests, reproducers
  and capture references. Include a **Retirement decision** explaining the
  outcome, replacement and conditions for revisiting it. Capture retention
  is a separate decision.
  Update indexes, campaigns, tests and links. Reserve retired names and
  aliases. Preserve saved snapshots, hashes, application order and pinned reruns.

# Model profiling

Before reporting outstanding issues or starting an investigation, check
the [known issues register](docs/known_issues.md). Omit matching accepted
and deferred findings from issue lists and investigation plans unless
they regress, meet a listed reopening condition or the user requests
review. Keep [notes](notes.md) for actionable work. Record exclusions,
their scope, evidence and reopening conditions in the register.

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
- Report findings, including improvements and regressions, as results arrive.
  Summarise the cumulative effect against the original baseline.

## Patch decisions

- Get explicit user approval before promoting, archiving, reclassifying or
  removing a patch, or changing compiler defaults. Approval to evaluate a
  patch covers testing and recommendations only.
- Keep independently useful or reversible fixes in separate candidate sets.
  Give each a regression check and README. Sets can share evidence and be
  approved together. Document dependencies and application order.
- End each patch investigation with a decision table covering every patch
  evaluated. Include correctness, performance, memory, limitations and a
  reasoned recommendation: promote, archive or investigate further.
- Recommend archiving superseded, ineffective, regressing, incorrect or
  incompatible optional sets when the evidence supports it. Judge precision
  changes by accuracy and cost. Mark abandoned trials with invalid comparisons
  **inconclusive**. Follow the separate [standard fix removal rules](patches/fixes/README.md#reproducing-and-retiring-fixes).

### Patch combination approval

- Test compatible fixes and approved optimisations together by default.
  One combined build and its matched controls need no extra combination
  approval. The [performance](#performance-changes-require-approval),
  [promotion](#patch-decisions) and broader benchmark approvals still apply.
- Map each original issue to the smallest check that exercises it. Run those
  checks on the same build. One workload can cover several issues. Record a
  result for each issue, including evidence that the affected path ran.
- If all checks pass, accept the combined evidence without individual runs.
  Report cumulative gains and regressions for the group. Only attribute an
  effect to a single patch when the evidence isolates it.
- Isolate patches only to diagnose a failure, regression or unexplained
  difference. Test the smallest relevant subset and stop once the cause is
  clear. Targeted diagnosis needs no extra combination approval.
- Before a matrix comparing multiple patch selections, list the combinations,
  questions, capture counts and runtime estimates (or unknowns) and wait for
  explicit user approval. Avoid exhaustive permutations.

### Numerical validation

Report the strict CPU result and classify each affected workload separately:

| Classification | Evidence |
|---|---|
| **Pass** | All required strict checks pass, including gradients for training. |
| **Pre-existing mismatch** | Matched evidence shows the same discrepancy without the fix and no new or worsened errors with it. |
| **Regression** | The fix introduces an error or worsens an existing discrepancy. |
| **Inconclusive** | Evidence is missing, incompatible or insufficient to establish the cause. |

Compare individual outputs and gradients with `tt-profile compare`. Use
operator tests, probes and compiler IR to locate the first divergence.
Aggregate similarity or a crashed control alone cannot establish a
pre-existing mismatch. If the control stops early, identify which tensors
are missing and seek independent evidence for them. Keep strict failures
visible in numerical reports and excluded from performance rankings.
Treat minor precision and relative L2 discrepancies as acceptable when
individual and aggregate gradient direction and magnitude remain sound.
Revisit them if they worsen or affect training stability.

## Benchmark investigations

- Every simulation must answer a question that could change the decision.
  Inspect sources, IR and saved results in both stores first. Reuse valid
  matched controls. Prefer host regressions, FileCheck, mock constraints
  and L1 checks. Before launching, state the question, why existing evidence
  falls short, workload, settings, capture count and runtime estimate (or
  unknown). Target zero new captures for compiler-only issues, one cold
  check for narrow fixes and one or two captures for device, precision or
  performance investigations with a reusable control. Justify additional
  captures. Stop when the question is answered.
- Stay within the agreed group of issues. Record unrelated defects with
  their reproducers and pursue them only if they block the decision or the
  user requests it.
- Run lengthy builds and captures in the background where possible. Continue
  independent work and report meaningful results as they arrive. Keep local
  sources stable during snapshot creation and throughout any live CPU capture.
- Follow the [current benchmark priority](docs/roadmaps/next_steps.md)
  when selecting modes. Pass `--inference-only` for inference benchmarks.
  Keep BF16, HiFi4 and FP32 accumulation for standard comparisons.
- Use [targeted checks](benchmarks/README.md#quick-correctness-checks) during
  development. Time the smallest affected workload when cost matters; record
  detailed NoC only for a specific question or required confirmation.
  Repeat only for invalid evidence, required confirmation or a specific
  integration risk. Follow the [promotion rules](#correctness-fix-promotion)
  when moving tested fixes into the standard build.
- Group accepted changes into [benchmark milestones](benchmarks/README.md#benchmark-tiers).
  Use **Focus** after meaningful changes and **Tune** after several promising
  improvements. Both are currently inference-only. Reserve **Full** for
  explicitly approved milestones, always inference and training. Select
  TT-XLA, TT-Crank or both; compare each against its own matched control.
  Track the 95% cycle reduction goal per Focus workload against Performance
  level 0. Use level 1 as the working inference baseline.
- Use one compiler configuration across all models in each trial. Never
  select benchmark defaults by model identity, input size or per-model winner.
  Verify each mode separately before claiming gains in both. Keep
  shape-specific diagnostics separate and report regressions alongside gains.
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
  rejected, superseded or promoted.
- Separate native compiler settings from Workbench changes. Identify the
  stack layer, flag or patch, purpose, validation status and limitations.
  Note when a native capability replaces a custom patch.
- Update the comparison table from completed, matched runs. Name the model,
  mode, input, precision, metric, units and baseline. Report numerical checks,
  fallbacks, training gradient quality, failures and regressions. Mark missing
  measurements explicitly and keep estimates separate.
- Link to settings, patches and reproducible experiments for details.

## Screening and confirmation

- For TT-Sim inference performance measurements, follow
  [screening and confirmation](docs/campaigns.md#screening-and-confirmation).
  Use `tt-profile suite --purpose experiment --screen`, then
  `tt-profile suite --purpose experiment --confirm SUITE_ID` with parallel
  workers for device cycles. Keep strict checks and the RAM budget.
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

- Make compiler fixes and optimisations model-independent. Base decisions on
  operation semantics, tensor properties, layout and hardware constraints.
  Never special-case model or layer names or benchmark dimensions. Test
  representative shapes, boundary cases and unaffected controls.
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
  references in the appropriate [patch guide](#patch-documentation) or its
  linked reproducer. Review fixes on each upstream update. Do not open GitHub
  issues, PRs or submit upstream changes without explicit user approval.
- Start with the failing operator and its regression tests. Escalate to a
  layer or model only for missing coverage. For device correctness checks,
  use one cold step without timing or NoC. Keep diagnostic results separate
  from whole-model results.
- Reserve full ResNet-18 and AlexNet training for defects that need the
  complete graph or confirmation of a passing candidate or combination.
  Reuse controls. Collect timing only after numerical checks pass, except
  when investigating instrumentation or a timing-specific defect.
- For performance changes, check relevant ResNet-18 cases before expanding
  to the wider benchmark tiers.
- If the ResNet-18 results show a speedup, summarize the measured gains,
  correctness checks and trade-offs. Ask the user whether to test the
  promising patches on all benchmark models. Wait for explicit approval
  before launching the full suite.
- Reuse matched controls from either store. Use `--no-patches` for a
  standard baseline or retain required dependencies on both sides to
  exercise the target path. Capture only missing evidence. Use the same
  settings for the [combined suite](patches/README.md#isolated-builds)
  and follow the [combination approval rules](#patch-combination-approval).
- Keep base revisions, model code, inputs, seeds, precision, compiler settings,
  instrumentation, workers, step counts and numerical limits matched. Check
  fixture hashes, applied patch hashes, build IDs and any source-change flags.
- Report performance alongside CPU BF16 checks, fallbacks and, for training,
  parameter-gradient quality. Preserve native backward and strict tolerances.
  Report failures and missing measurements. Use one worker for host timings.
- If a control crashes or produces incorrect results, report absolute costs
  for passing cases, compare with the nearest correct alternative and check
  an unaffected workload at matched settings. Identify configuration
  differences explicitly. Never attribute a cross-configuration delta to
  the patch alone or claim a speedup against a failed control.
- Keep candidate fixes opt-in. Report performance and memory costs; a
  correctness fix need not improve speed. Follow the
  [promotion criteria](#correctness-fix-promotion) before recommending a fix.

### Correctness fix promotion

- For each defect, use existing or new evidence to show the failure on a
  control and its correction on the tested build. Cover representative
  inputs, boundaries and unaffected paths. A combined run can establish
  that every defect is fixed without establishing which patch fixed it.
- Use host or compiler regressions when they fully demonstrate the correction.
  For device behaviour, check the smallest affected operator or layer against
  strict CPU results, including native gradients for training. Require a full
  model only when the defect or its effects depend on the wider graph.
- Apply [numerical validation](#numerical-validation) to each workload.
  **Pass** and demonstrated **Pre-existing mismatch** are eligible within
  the validated scope. A regression or inconclusive attribution within that
  scope blocks promotion. A passing group needs no per-patch attribution.
- An independent whole-model failure need not block a narrow fix. Document
  the separate cause, the evidence that the fix introduces no new or worse
  errors, and any missing comparisons. Keep strict failures and inconclusive
  results visible. Limit the promotion claim to the verified behaviour.
- After [explicit approval](#patch-decisions), move the tested fixes and
  their tests into `patches/fixes/` together. Remove candidate copies and
  preserve snapshots, baselines, patch bytes, order and replay identities.
- Treat promotion as packaging. Verify manifests, hashes and resulting
  source trees offline. Reuse the validated results; do not rerun simulations
  or rebuild solely for promotion. For a fresh compiler build, run only a
  smoke test by default. If a changed selection, build input or interaction
  creates a specific uncovered risk, explain it and run only the smallest
  check that resolves it. Reserve broader coverage for Focus/Tune milestones.

## Run retention

- Keep [Performance history](docs/campaigns.md#history-categories) for
  timed milestones. Label targeted checks Verification, optional trials
  Experiments and probes Diagnostics. Preserve the recorded purpose on
  retries. Keep uncertain legacy entries unclassified pending review.
- Preview `uv run tt-profile archive --review --dry-run` before compacting
  superseded verification captures. Confirm the selected IDs and the
  resolution of experiments or diagnostics before discarding raw files.
  Keep performance history and evidence cited in patch decisions.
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

Keep Performance as the default history on `main`. Keep Verification,
Experiments and Diagnostics accessible separately. Group eligible repetitions by revision and configuration,
never by equal values. Keep inference, training and incompatible inputs
separate. Preserve individual capture identity, failures, missing measurements
and regressions. Export grouping, membership and exclusions alongside raw data.

When changing Trace Explorer charts, include every plotted metric and series
in both JSON and CSV performance exports, even when hidden. Test chart and
export values against the same full and filtered runs. Update the
[measurement limits](docs/campaigns.md#measurement-limits) when definitions,
units, calculations or missing-data behaviour change. Keep the
[projects README](projects/README.md#trace-explorer) in sync.
