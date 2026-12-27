# Commit guidelines

- Group related changes into focused commits. Include tests with the changes they cover.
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

### Performance patch experiments

- Test each patch or patch combination on ResNet-18 first, using the input
  sizes and inference or training modes relevant to the change.
- If the ResNet-18 results show a speedup, summarize the measured gains,
  correctness checks and trade-offs. Ask the user whether to test the
  promising patches on all benchmark models. Wait for explicit approval
  before launching the full suite.
- Put each experiment in `patches/performance/<set>/<repo>/NN-description.patch`.
  Use the [suite runner](docs/profile-capture.md#test-performance-patches) to
  apply it. Keep experimental edits out of the installed TT checkouts.
- Run a baseline suite with no performance patches, then reuse its configuration
  for a separate candidate suite with `--patch <set>`. Repeat the flag in
  dependency order. Every model and variant in the suite shares the patch set.
- Keep base revisions, model code, inputs, seeds, precision, compiler settings,
  instrumentation, workers, step counts and numerical limits matched. Check
  fixture hashes, applied patch hashes, build IDs and any source-change flags.
- Report performance alongside CPU BF16 checks, fallbacks and, for training,
  parameter-gradient quality. Preserve native backward and strict tolerances.
  Report failures and missing measurements. Use one worker for host timings.
- Promote a fix to the [bootstrap series](patches/README.md) only after
  validating it across affected workloads and adding regression coverage.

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
