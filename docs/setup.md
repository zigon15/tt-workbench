# Blackhole simulator and TT-XLA setup

For CPU profiling, the [workspace quick start](../README.md#quick-start) is sufficient. TT-Sim also requires Git 2.43+, a C++20 compiler, CMake, Ninja, pkg-config, FreeType development headers and rootless Podman. Run setup from the repository root. The workspace uses Python 3.12 and [uv.lock](../uv.lock); [revisions.lock](../revisions.lock) pins the shared compiler stack. [Aligned TT-XLA](stack-alignment.md) and [TT-Crank](crank.md) share [backend revisions and fixes](stack-alignment.md#configurations) with separate builds and Python environments.

**Keep `output/` intact when cleaning builds.** It contains source checkouts, local changes, toolchains, patched builds and saved runs. Review [run retention](../AGENTS.md#run-retention) before reclaiming space.

## Checkout and output

`python3 scripts/workspace.py` prints the build root. The default is `main/output/`. To share a sibling `output/`, put `main` on its own line in the parent directory's `.tt-workbench` file.

| Under `output/` | Contents |
|---|---|
| `toolchains/` | Shared tools such as TT-NPE |
| `stacks/{xla,crank}/` | Independent frontend installations. Existing `stacks/aligned/` is reused by TT-XLA when `stacks/xla/` is absent. |
| `cache/performance/` within each stack | Optional builds |
| `runs/`, `experiments/` | [Capture stores](campaigns.md#isolated-execution); `--output` changes only the capture store |

Keep writable installations separate. Manual bootstrap and builds require an idle workspace.

## Compiler cache retention

`tt-profile cache` previews optional TT-XLA builds idle for at least seven days. Use `--local` for a preview from the development CLI without syncing the snapshot environment. Both registered stores supply suite and campaign references. Custom stores remain independent.

`--days N --yes` applies a one-off cleanup. `--auto-days N --yes` instead stores an opt-in policy for that stack and run store. It runs under the build lock before patched preparation; zero disables it. Automatic decisions are recorded in `cache/retention-last.json`. A different store skips the policy.

Active and paused campaigns protect pending patches as well as prepared builds. Missing snapshots, changed sources or unverifiable references block cleanup. Eligible trees move from `cache/performance/` to `cache/retained/` before removing only ignored compiler build and installation directories. Git repositories, patch snapshots, build manifests, Python environments, standard stacks and captures remain. Later reuse requires a fresh build. The preview counts allocated bytes; shared filesystem blocks may reduce actual savings.

## Bootstrap

```bash
python3 scripts/bootstrap.py
python3 scripts/bootstrap.py --check
```

Bootstrap (Python 3.9+) fetches pinned repositories and recursive submodules, applies [standard fixes](../patches/fixes/README.md) and creates reproducible detached commits. It accepts branches with the same tree based on the pin. Save divergent work first. Rerun bootstrap after changing a standard fix. `--check` verifies origins, revisions, patched trees and submodules offline. [Optional patches](../patches/README.md#isolated-builds) use isolated builds.

## Isolated stack

To prepare the [snapshot runtime](campaigns.md#isolated-execution) and bootstrap TT-XLA from a clean development checkout:

```bash
uv run tt-profile workspace init --bootstrap
uv run tt-profile build simulator
uv run tt-profile build tracy
uv run tt-profile smoke
```

Use `build crank` and `smoke --frontend crank` for TT-Crank. Allow space for independent builds. Existing installations are left in place. On a change of compiler pins or standard fixes, check the required revision and repeat the relevant setup before capturing or resuming.

## Ubuntu 24.04 source build

The first build needs substantial disk space and network access for the CI image, SFPI and Python wheels. [The stack build](../scripts/stack.sh) uses TT-XLA's pinned CI image and its LLVM/MLIR to build TT-Metal, TT-MLIR and TT-XLA with profiling and runtime debug enabled. `JOBS` limits build concurrency (XLA defaults to four) independently of capture workers. A local LLVM build requires a fresh tree and `LOCAL_LLVM=1` for subsequent builds and runs.

The simulator build verifies PCI ID `1e52:b140` and stages `libttsim.so` beside `soc_descriptor.yaml`. Leave `TT_METAL_RUNTIME_ROOT` and `TT_PJRT_PLUGIN_DIR` unset for managed captures. The runner sets simulator paths, slow dispatch and SFPLOADMACRO in the child process.

The smoke test checks a synchronised 32×32 addition element by element. Smoke tests and captures refresh the stack when build inputs change. `build/profile-stack.json` inside each installation records inputs and binary hashes; workers verify loaded libraries. Local regression tests use `uv run pytest -q`. Set `TEST_TTSIM=1` only for intentional simulator tests.

## Optional TT-NPE

For [offline NoC simulation](campaigns.md#tt-npe-timelines), use Linux x86-64 with AVX2, Git, GCC 12+, CMake, Ninja, Python development headers, `prlimit` and `zstd`. Initial setup downloads the [pinned estimator and Blackhole model](../packages/tt-trace/src/tt_trace/npe/__init__.py) and CMake dependencies.

```bash
JOBS=$(nproc --ignore=2) uv run tt-profile npe setup
uv run tt-profile npe status
uv run tt-profile npe simulate CAPTURE_ID --step 0
uv run tt-profile npe report CAPTURE_ID --step 0
```

The build uses the stack lock and a separate install under `output/toolchains/tt-npe/` per revision, routing patch and Python ABI. Repeat setup after a routing patch change. No compiler stack rebuild or TT-Sim capture is required. Use a saved full Blackhole trace with `inputs/soc_descriptor.yaml` and `reports/events.json`. The same reader handles archived NoC records. `report` reads the cache without loading the estimator.

Each job processes one dispatch at a time. The native child has a 4 GiB address-space limit and a 120 s deadline per dispatch. A failed or interrupted job retains completed dispatches. Rerun the same selection to resume. Exit 2 indicates incomplete coverage. `output/cache/npe/` holds compressed timelines and manifests keyed by trace, descriptor, estimator, device model, settings and schema. Removing this cache requires regeneration; captures remain unchanged.

## Compatibility

The pinned Blackhole simulator exposes 13×10 workers. The stock P150 mock masks two of 14 columns, leaving 12×10. [Workbench](../projects/profiler/src/profiler/op_model.py) prepares a private descriptor with one column masked for TT-XLA and compiled or regional [Crank](crank.md#choose-execution) at every optimisation level, including the default. TTIR passes can query the mock before the optimiser runs. Preparing the descriptor leaves the optimiser settings and grid validation unchanged.

TT-XLA uses a runtime overlay. Crank binds the verified P150 file read-only because the extension resets its runtime root. Eager Crank skips the mock. Timed captures independently override BRISC firmware to flush profiler buffers before completion. Both overrides require recognised source hashes and leave installed files unchanged. The manifest records the descriptor hash in `op_model`; new level 0 captures have a different cache and comparison identity from older captures without that field. [Standalone FileCheck](../patches/README.md#standalone-regressions) uses its own dispatch mode and matching mock grid.

Historical measurements remain readable offline. To check the installed trees without building, use `python3 scripts/bootstrap.py --check` and `python3 scripts/bootstrap.py --frontend crank --check`. Changed launchers invalidate build receipts. Refresh Crank with `uv run tt-profile build crank` before use. TT-XLA rechecks and refreshes its build before the next smoke test or capture.

When updating pins, follow `third_party/CMakeLists.txt` from TT-XLA through TT-MLIR to TT-Metal, then `tt_metal/{ttsim,sfpi}-version`. Match PyTorch/XLA and TT-Lang to their wheel revisions. Keep TT-Lang's TT-Metal submodule pinned independently. TT-XLA's `scripts/build_torch_xla.sh` defaults to a moving branch and can bypass the pins. Recheck [wheel-specific fixes](../patches/fixes/README.md#batchnorm-and-upgrades).
