# Git and development

- Prefer one commit per completed feature, fix or investigation milestone across requests, including tests, docs, configuration and agent guidance. Split independently reversible work. Avoid automatic per-request or intermediate commits. Commit before captures when needed for reproducibility; preserve referenced commits.
- Check related unpushed commits first. Use `type(scope): summary` (scope optional; feat, fix, refactor, build, test, doc or chore; brief lowercase imperative, no trailing punctuation).

# Documentation

- Never hard-wrap Markdown prose. Keep each paragraph, including list paragraphs, on one source line. Preserve intentional breaks.
- Write non-README technical docs for compiler engineers. Explain mechanisms, constraints, decisions, measured effects and limitations. Keep walkthroughs in READMEs.
- Report investigations in full as work proceeds. In permanent docs, consolidate by finding and replace obsolete accounts. Preserve original baselines, significant negative results and the evidence needed to reproduce or reassess decisions. Omit routine execution history.
- Give each finding one authoritative home. Keep patch-specific evidence in the patch README. Elsewhere summarise the implications and link to the evidence.
- Preserve cited capture and campaign IDs when consolidating docs. [Archive protection](packages/tt-trace/src/tt_trace/retention.py) reads them from Markdown.
- Cover architecture, setup and decisions. Program READMEs need purpose, output, steps, prerequisites and a minimal working example. Keep plans, phases and priorities in `docs/roadmaps/`; maintain [next steps](docs/roadmaps/next_steps.md).

## Patch decisions

- Read-only [discovery](#investigation) may proceed. Before drafting or implementing each optimisation, present the issue, available cycles, dispatches and IR, stack layer, proposed mechanism, expected benefit, uncertainties, accuracy, gradient, memory and compatibility risks, and matched verification. Obtain approval again for material changes.
- Require separate approval for compiler defaults and patch promotion, retirement, removal or reclassification. Keep candidates, performance and precision changes opt-in.
- Never open GitHub issues or PRs, submit upstream changes or reduce RAM reservations without approval.
- Use Workbench wherever supported. For missing functionality, explain the need and CLI/Explorer integration. Offer native support with tests/docs (recommended) or a temporary investigation-specific script. Await explicit choice before either, including inline workarounds. Document exceptions, scope and limitations; preserve provenance, checks, limits and approvals.

## Patch combination approval

- Test compatible fixes and approved optimisations together by default. One shared build plus matched controls needs no extra combination approval. Map each issue to its smallest check, share workloads and record results and path evidence per issue. Accept passing groups without individual runs; attribute individual effects only with isolated evidence.
- Without further combination approval, isolate only the smallest subset explaining failures, regressions or unexpected differences. Stop once explained. Before any selection matrix, obtain approval for combinations, questions, capture counts and runtime estimates (state unknowns). Avoid exhaustive permutations.

## Correctness, performance and precision patches

- Check performance changes on relevant ResNet-18 cases before expanding. On speedup, report measured gains, correctness and trade-offs; ask before testing across all models and await approval. Full always requires explicit milestone approval.
- Keep changes model-independent: use semantics, tensors, layouts and hardware constraints. Never specialise by model, layer name or benchmark dimensions. Use one compiler configuration per trial across models; never choose defaults by identity, input size or individual winners. Separate shape diagnostics.
- Default to native arithmetic. Validate discarded rounding separately from alternative arithmetic or accumulation orders. Before recommending precision patches, compare matched accuracy and cost with and without them. One backward pass cannot establish convergence.

# Investigation

- Before investigating or listing issues, check [known issues](docs/known_issues.md). Omit accepted/deferred findings unless regressed, reopened under listed conditions or requested. Record exclusions, scope, evidence and reopening criteria there; keep notes actionable.
- Stay within approved issues. Record unrelated defects and reproducers; pursue only blockers or requested work. For every suspected or confirmed defect, review related code read-only across both frontends, shared helpers, operators, kernel variants, layouts, forward/backward and mirrored operands. Use tests, IR and saved dispatches to report confirmed, suspected and unaffected paths separately by impact and exposure. Group related fixes for combined validation.
- Before proposing optimisations, read [Optimisation overview](docs/optimisations.md). Inspect pinned TT-XLA, TT-MLIR, TT-NN and TT-Metal passes, kernels, defaults and overrides through generated code. Prefer exposing working native options. Report existing, optional, inaccessible, incompatible and missing capabilities. Verify matched combinations in IR and dispatches; identify each workload’s fastest correct unpatched configuration tested. Preserve historical baselines.
- Keep the optimisation overview concise. Separate native settings from Workbench changes; give layer, flag/patch, purpose, status, limitations and matched results. Summarise significant rejected techniques and link to evidence.

## Validation guards and native kernel fixes

Prefer narrow guards when a correct alternative exists. Verify selection in IR and dispatches, outputs, native gradients, supported cases and direct callers. When introducing, measuring or superseding workarounds, update the [kernel backlog](docs/roadmaps/kernel_improvements.md) with links, extra conversions, dispatches, memory, cycles and unknowns. Faster native support requires separate optimisation approval and matched comparison against the working workaround. Retain guards until replacements pass and removal is approved.

# Builds and execution

- Use [TT snapshots](docs/campaigns.md#isolated-execution), Workbench stack locks and private builds. Use `--experiment` for investigations and controls (`output/experiments/`); committed snapshots for official milestones and necessary standard checks (`output/runs/`). Review all local files before `--allow-dirty` (includes nonignored untracked files). Freeze sources during snapshot creation and live CPU captures. Verify snapshot ID and destination; resume development once frozen. Preserve capture and campaign pins.
- Set `JOBS=$(nproc --ignore=2)` (minimum one) on builds and possible rebuilds, independently of workers and RAM. To change parallelism, stop Ninja cleanly and resume the same snapshot/build directory without cleaning. Background long builds and captures; continue independent work.
- Every new `tt-profile run` or `suite`, including presets, screens and confirmations, requires `--purpose`: `performance` timed milestones, `verification` fix checks, `experiment` trials, `diagnostic` probes. Tiers set purpose; omit on `--retry`/`--rerun` to inherit. Leave uncertain legacy history unclassified.
- Before simulation, inspect sources, IR and saved results in both stores. Reuse valid controls. State the decision-changing question, evidence gap, workload, settings, count and runtime estimate or unknown. Prefer host regressions, FileCheck, mock constraints and L1 checks. Target zero compiler-only captures and one or two precision/performance captures with reusable control. Justify extras; stop when answered.

## Workers and memory

- Look for two or three complementary checks sharing a build. Run independent correctness checks (including eligible training) in parallel in one suite within worker/RAM limits. Keep one when sufficient. Use `--workers 1` for TT-Crank, exclusive training, host timing, single-worker controls and suspected concurrency issues.
- On every review use `tt-profile compilation ID --json` to compare peak host RSS against reservations across completed like-for-like repeats. Flag overruns and missing data; cancellations may miss peaks. For conservative reservations report maximum, proposal, margin and concurrency impact before seeking approval. Preserve system margin and exclusive training.
- [Adaptive workers](docs/campaigns.md#worker-memory) are opt-in. Match mode, RAM target and worker cap; inspect concurrency, swap and pressure in `resources.csv`. Deadlines optional; inspect stage, log activity and peak RSS before cancelling quiet workers.

# Validation and benchmarking

- Match revisions, model code, inputs, seeds, precision, compiler settings, instrumentation, workers, steps and numerical limits. Check fixture and patch hashes, build IDs and source-change flags. Use `--no-patches` or retain required dependencies on both sides. Standard: BF16, HiFi4, FP32 accumulation.
- Start with [targeted operator tests](benchmarks/README.md#quick-correctness-checks); escalate only for missing coverage. Device correctness: one cold step without timing or NoC. Reserve full ResNet-18/AlexNet training for graph-dependent defects or passing candidate/group confirmation. Time only after numerical success except instrumentation/timing defects. Time the smallest relevant workload; detailed NoC only for specific questions or required confirmation. Repeat only for invalid evidence, required confirmation or specific integration risk.

## Numerical validation

Never relax tolerances, change references or bypass native backward. Classify each workload and report strict CPU BF16 results, including training parameter gradients. Use `tt-profile compare` per output and gradient; locate first divergence with operator tests, probes and IR. Identify missing tensors after early stops and seek independent evidence. Neither aggregate similarity nor a crashed control alone establishes a pre-existing mismatch.

| Classification | Required evidence |
|---|---|
| Pass | All strict checks pass. |
| Pre-existing mismatch | Matched discrepancy without fix; no new or worse errors. |
| Regression | New or worsened discrepancy. |
| Inconclusive | Missing, incompatible or insufficient evidence. |

Accept minor precision/relative L2 differences when individual and aggregate gradient directions and magnitudes remain sound; revisit worsening or instability. Keep strict failures visible and unranked.

Report findings as they arrive, including cumulative gains and regressions against original controls. Separate modes and diagnostics from whole models. Give workload, input, precision, baseline, metrics, units, device span, cycles, dispatches, timing coverage, memory, fallbacks, numerical and gradient quality, failures and missing data. Separate measurements from estimates. For failed controls report passing absolute costs and compare nearest correct alternatives plus matched unaffected workloads. Identify configuration differences. Never claim speedups from failed controls or correctness, attribute mixed deltas to one patch, invent percentages or infer device cost from compilation time.

## Campaigns

- Follow [priorities](docs/roadmaps/next_steps.md) and [tiers](benchmarks/README.md#benchmark-tiers). Group accepted changes: Focus after meaningful changes, Tune after several promising improvements (both inference-only, `--inference-only`); Full covers inference and training. Compare TT-XLA and/or TT-Crank against respective controls. Track 95% cycle reduction per Focus workload versus Performance level 0; work from level 1 for inference.
- Match TT-XLA modes: Performance (`default`) for new benchmarks, Diagnostics (`metadata`) for attribution and original Focus comparisons; preserve rerun modes. For TT-Sim inference follow [screening and confirmation](docs/campaigns.md#screening-and-confirmation): `tt-profile suite --purpose experiment --screen`, then `--confirm SUITE_ID` replacing `--screen`. Parallelise device cycles subject to worker exceptions. Verify unpatched references separately.
- Use `tt-profile benchmark validate` then `benchmark run` with identical selection; review `benchmark report ID`. For multistage [campaigns](docs/campaigns.md), `campaign validate FILE` before `campaign run FILE`. Use `--background` for long runs. Keep models in `models/`, campaigns and relatively referenced presets in `benchmarks/{campaigns,presets}/`; `benchmarks/archive/` is historical.
- Use individual runs/suites for isolated investigations, `sweep` for matrices, `leaderboard` for rankings/presets, `analyse` for compiler evidence/bottlenecks and Trace Explorer for interactive analysis.

# Patch lifecycle

- Maintain one compiler revision lock and one ordered standard series for both frontends. Determine optional patch compatibility from repository targets, changed source paths and dependencies. Names are stable identifiers. Verify shared backend application on both frontend trees; record build, correctness and performance evidence separately for each frontend. Keep historical compiler identities distinct in offline reporting.

- Follow [selection and build rules](patches/README.md). Keep independently useful or reversible changes in separate named sets with regressions. Start unvalidated fixes and tests in `patches/candidates/`. Share one isolated patched build per suite across optional categories. Preserve unique names, application order, hashes, snapshots and replay identities. Select split parts explicitly in new campaigns; retain original manifests and bytes for pinned reruns.
- Maintain short linked indexes for [performance](patches/performance/README.md), [standard fixes](patches/fixes/README.md), [candidates](patches/candidates/README.md) and [precision](patches/precision/README.md) throughout. One `<set>/README.md` across repositories; patches in `<set>/<repo>/`, standalone regressions in `tests/` there. Keep historical aliases only in central index.
- Start with purpose, status, component and stack. **Problem**: trigger, cause, symptom, affected revisions, reproducer. **Solution**: mechanism, dependencies, order, unaffected paths; illustrate complex changes. Separate **Performance** (prefer before/after tables) and **Validation**. Link sources, tests, controls, capture IDs and shared results; identify combinations, invalid comparisons, limitations, upstream references and standard removal criteria. Rate unmeasured risk negligible/low/moderate/high/unknown with likely compute, L1, bandwidth, NoC, dispatch, parallelism or compilation effects.
- End investigations with a decision table per patch: correctness, performance, memory, limitations and justified promotion, archival or further investigation. Recommend archiving superseded, ineffective, regressing, incorrect or incompatible optional sets. Mark abandoned invalid trials inconclusive. Review each upstream update under [standard removal rules](patches/fixes/README.md#reproducing-and-retiring-fixes).

## Correctness fix promotion

- Demonstrate each control failure and correction, representative inputs, boundaries and unaffected paths. Host/compiler evidence suffices when complete; otherwise require smallest affected strict device checks. Require whole models only for graph-dependent effects. Only Pass or demonstrated Pre-existing mismatch qualifies within scope. Document independent wider failures, attribution, missing evidence and absence of new/worse errors. Limit claims accordingly.
- After approval move tested sets and tests together to `patches/fixes/`, removing candidate copies. Preserve `repo/filename.patch` IDs and bytes. Verify manifests, hashes and resulting trees offline. Reuse evidence; no rebuild or simulation solely for promotion. Fresh builds default to smoke tests; explain uncovered selection/build/interaction risks and run minimal checks. Reserve broader checks for Focus/Tune.
- After retirement approval move whole unchanged sets to [archive](patches/archive/README.md) under `patches/archive/<category>/<set>/`. Keep tests, reproducers and references. Add **Retirement decision** (outcome, replacement, reopening criteria). Reserve names and aliases; update indexes, campaigns, tests and links. Decide capture retention separately.

# Run retention

- Follow [history retention](docs/campaigns.md#history-retention). Preview `uv run tt-profile archive --review --dry-run` for superseded verification; confirm IDs and resolution of experiments/diagnostics. Preserve performance history and cited evidence.
- Review after sweeps. Before large sweeps, after campaigns and on low space run `uv run tt-profile archive --superseded --dry-run`. Normally retain seven days of full traces. Archive older matches only with newer fully timed, equally checked passing replacements without fallbacks and ≥5% better median device span. Inspect pairs before `--yes`; use `--keep ID` or scope with `--models`.
- Protect active runs, original controls, pinned/referenced baselines, newest and fastest passing results per workload, independent unpatched references, diagnostics and unresolved failures. Never routinely delete runs. Report archived IDs and actual savings. Archive verifies `reports/measurements.zip` and records SHA-256 before permanently removing raw profiles, outputs and redundant files. History, fixtures, patches, checks, trace inspection and exports survive; replay and raw comparisons do not.

# Trace Explorer

Default to Performance on `main`; expose Verification, Experiments and Diagnostics separately. Group eligible repetitions by revision and configuration, never equal values. Separate modes and incompatible inputs. Preserve capture identities, failures, missing values and regressions. Export raw data, grouping, membership, exclusions and every plotted metric and series (even hidden) in JSON and CSV. Test charts and exports against identical full and filtered runs. Maintain [Explorer docs](projects/README.md#trace-explorer) and update [measurement limits](docs/campaigns.md#measurement-limits) for definition, unit, calculation or missing-data changes.
