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

When changing Trace Explorer charts, include every plotted metric and series
in both JSON and CSV performance exports, even when hidden. Test chart and
export values against the same full and filtered runs. Update the
[metric guide](docs/profile-analysis.md#metric-meanings) with chart names,
fields, units, calculations and missing-data behavior, and keep the
[projects README](projects/README.md#trace-explorer) in sync.
