# Blackhole simulator and TT-XLA setup

For CPU profiling, the [workspace quick start](../README.md#quick-start)
is sufficient. TT-Sim also requires Git 2.43+, a C++20 compiler, CMake,
Ninja, pkg-config, FreeType development headers and rootless Podman.
Run setup from the repository root. The workspace uses Python 3.12 and
[uv.lock](../uv.lock); [revisions.lock](../revisions.lock) pins the default
TT-XLA stack. [Aligned TT-XLA](stack-alignment.md) and [TT-Crank](crank.md)
share compiler revisions but use isolated builds and Python environments.

**Keep `output/` intact when cleaning builds.** It contains source checkouts,
local changes, toolchains, patched builds and saved runs. Review
[run retention](../AGENTS.md#run-retention) before reclaiming space.

## Grouped worktrees

For sibling worktrees, put a plain `.tt-workbench` file in their parent
with one checkout directory name per line. The standard layout is:

```text
main
candidate
bench
```

From `main`, create `candidate` once with `git worktree add -b candidate
../candidate HEAD`. Workbench creates and manages detached `bench`.
Other registered feature checkouts follow `main`'s execution defaults.

| Checkout | Default TT execution | Default capture store |
|---|---|---|
| `main` · development and accepted changes | Committed revision in `bench` | `output/runs/` |
| `candidate` · patch investigations | Local | `output/experiments/` |
| `bench` · managed verification | Pinned by launcher | Launcher's store |

Both stores live under the parent directory. [Capture lookup](campaigns.md#isolated-execution)
spans both; diagnostics stay under `output/diagnostics/`.
The primary checkout keeps its compiler installation under `output/`;
each linked checkout uses `output/builds/<directory>/` for writable
sources, build records, toolchains and caches. Stack directories, revision
checks and patch fingerprints still separate compiler configurations.
`python3 scripts/workspace.py` prints the current checkout's build root. Each
checkout has its own `.venv`. Without the marker the original
checkout-local layout applies. `--output` overrides the run store only.
Use [isolated stack setup](#isolated-stack) from `main`. Inside `candidate`,
run `uv sync --locked`, then use [bootstrap](#bootstrap) and the
[local build](#ubuntu-2404-source-build). Keep its standard checkout clean;
optional patches use separate build trees. Sync a clean, integrated branch
with `git merge --ff-only main` between investigations.

## Compiler cache retention

`tt-profile cache` previews optional TT-XLA builds idle for at least seven
days. `main` targets `bench` by default; `candidate` uses its private cache.
Use `--local` for the
launching checkout. Select the aligned stack with `--stack aligned`. Both registered
stores supply suite and campaign references. Custom stores remain independent.

`--days N --yes` applies a one-off cleanup. `--auto-days N --yes` instead
stores an opt-in policy for that stack and run store. It runs under the
build lock before patched preparation; zero disables it. Automatic decisions
are recorded in `cache/retention-last.json`. A different store skips the policy.

Active and paused campaigns protect pending patches as well as prepared
builds. Missing snapshots, changed sources or unverifiable references block
cleanup. Eligible trees move from `cache/performance/` to `cache/retained/`
before removing only ignored compiler build and installation directories.
Git repositories, patch snapshots, build manifests, Python environments,
standard stacks and captures remain. Later reuse requires a fresh build.
The preview counts allocated bytes; shared filesystem blocks may reduce
actual savings.

## Bootstrap

```bash
python3 scripts/bootstrap.py
python3 scripts/bootstrap.py --check
```

Bootstrap (Python 3.9+) fetches pinned repositories and recursive submodules,
applies [standard fixes](../patches/fixes/README.md) and creates reproducible
detached commits. It accepts branches with the same tree based on the pin.
Save divergent work first. Rerun bootstrap after changing a standard fix.
`--check` verifies origins, revisions, patched trees and submodules offline.
[Optional patches](../patches/README.md#isolated-builds) use isolated builds.

## Isolated stack

The [managed worktree](campaigns.md#isolated-execution) needs its own
compiler installation for TT-Sim. CPU runs and benchmark previews only
require the isolated Python environment. From the development checkout:

```bash
uv run tt-profile workspace init --stack reference
uv run tt-profile build simulator --isolated
uv run tt-profile build tracy --isolated
uv run tt-profile smoke --isolated
```

Use `--stack aligned` for the aligned stack. Use `build crank --isolated`
and `smoke --frontend crank --isolated` for TT-Crank. Allow space for
independent builds. Existing installations are left in place. On a change
of compiler pins or standard fixes, check the required revision and repeat
the relevant setup before capturing or resuming.

## Ubuntu 24.04 source build

```bash
uv run tt-profile build simulator
uv run tt-profile build tracy
uv run tt-profile smoke
```

The first build needs substantial disk space and network access for the CI
image, SFPI and Python wheels. [The stack build](../scripts/stack.sh) uses
TT-XLA's pinned CI image and its LLVM/MLIR to build TT-Metal, TT-MLIR and
TT-XLA with profiling and runtime debug enabled. `JOBS` limits build
concurrency (default 16) independently of capture workers. A local LLVM
build requires a fresh tree and `LOCAL_LLVM=1` for subsequent builds and runs.

The simulator build verifies PCI ID `1e52:b140` and stages `libttsim.so`
beside `soc_descriptor.yaml`. Leave `TT_METAL_RUNTIME_ROOT` and
`TT_PJRT_PLUGIN_DIR` unset for managed captures. The runner sets simulator
paths, slow dispatch and SFPLOADMACRO in the child process.

The smoke test checks a synchronised 32×32 addition element by element.
Smoke tests and captures refresh the stack when build inputs change.
`output/build/profile-stack.json` records inputs and binary hashes; workers
verify loaded libraries. Local regression tests use `uv run pytest -q`.
Set `TEST_TTSIM=1` only for intentional simulator tests.

## Compatibility

At optimisation levels 1 and 2, workers reconcile the compiler's 12-column
mock grid with the 13-column simulator descriptor. Timed captures override
BRISC firmware to flush profiler buffers before completion. Both overrides
require recognised source hashes and leave installed files unchanged.

When updating pins, follow `third_party/CMakeLists.txt` from TT-XLA through
TT-MLIR to TT-Metal, then `tt_metal/{ttsim,sfpi}-version`. Match PyTorch/XLA
and TT-Lang to their wheel revisions. Keep TT-Lang's TT-Metal submodule
pinned independently. TT-XLA's `scripts/build_torch_xla.sh` defaults to a
moving branch and can bypass the pins. Recheck [wheel-specific fixes](../patches/fixes/README.md#batchnorm-and-upgrades).
