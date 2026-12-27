# TT-XLA compiler alignment

**Decision: keep the reference stack as the default.** This is an opt-in
compatibility investigation. Both aligned frontends passed a Blackhole
addition and Tiny MLP inference. Matched ResNet-18 measurements and CNN
gradient checks are still required before promotion.

## Configurations

| Component | TT-XLA reference | TT-XLA aligned | TT-Crank aligned |
|---|---|---|---|
| Source lock | [reference](../revisions.lock) | [aligned](../revisions.aligned.lock) | [Crank](../revisions.crank.lock) |
| TT-XLA base | `9570c9b7` | `9570c9b7` | — |
| TT-MLIR | `c282803f` | `7dfb8586` | `7dfb8586` |
| TT-Metal / TT-NN | `d04395ed` | `cffd1752` | `cffd1752` |
| Blackhole TT-Sim | 1.10.3 | 1.10.8 | 1.10.8 |
| Tracy | 0.13.3 | 0.14.1 | 0.14.1 |
| SFPI requested by Metal | 7.72.0 | 7.79.0 | 7.79.0 |
| Worker PyTorch | 2.11.0 | 2.11.0 | 2.10.0 |
| Standard corrections | [reference series](../patches/fixes/README.md) | TT-XLA wheel correction | none |

Use **New run → TT-Sim → Frontend → Compiler stack**. TT-XLA defaults to
Reference. Crank uses Aligned. CPU runs have no stack setting. Keep each
suite and campaign on one TT frontend and stack. Runs without a stack field
keep their historical defaults.

## Reproduce

Use the [Ubuntu/Podman prerequisites](reference.md#ubuntu-2404-source-build)
in a separate checkout. No existing TT-XLA installation is required.

```sh
uv sync --locked
python3 scripts/bootstrap.py --stack aligned
python3 scripts/bootstrap.py --stack aligned --check
uv run tt-profile build simulator --stack aligned
uv run tt-profile build tracy --stack aligned
uv run tt-profile smoke --frontend xla --stack aligned
```

Smoke builds the compiler if needed, checks the plugin on a Blackhole
addition and records the verified build. To configure both CMake projects
without compiling, use `bash scripts/stack.sh --aligned configure`. For a
manual rebuild use `uv run tt-profile build stack --stack aligned`.
Default build limits are four jobs and 16 GiB (`JOBS`, `ALIGNED_BUILD_MEMORY`).

Sources, virtual environments, compiler builds, Tracy tools and optional
patch copies live under `output/stacks/aligned/`. Crank uses
`output/stacks/crank/`. The reference continues to use `output/upstream/`
and `output/toolchains/`. Each worktree has its own `output/`. The run store
can be opened offline from any of them. Use separate writable builds even
with common pins: XLA needs StableHLO and PJRT, while Crank builds a PyTorch
extension. Their CMake options, Python packages and entry points differ.
When consolidating an XLA build from a sibling checkout, the launcher detects
the prior CMake source path and maps the current stack there inside Podman.
The former checkout is unnecessary. Crank's native extension and virtual
environment should remain at their original build paths.

The aligned build records the image digest, exact source revisions, lock,
requirements and library hashes. Optional builds also retain patch bytes,
hashes and final source trees. Kernel caches include the build ID and
instrumentation. The worker checks loaded libraries. The same verified
TT-Sim release binary is required on both aligned paths. Keep its absolute
path, environment and simulator descriptor local to each stack.

## Compatibility findings

- The TT-MLIR change spans 192 commits. LLVM `4efe170d`, StableHLO `0a4440a5`
  and Shardy `edfd6730` are unchanged. The main runtime API headers inspected
  are unchanged. TT-NN FlatBuffer schemas changed, including control flow,
  transformer and TTML operations. Rebuild binaries from source.
- Both CMake configurations succeeded with `TTMLIR_SOURCE_DIR_OVERRIDE`
  and `TTMLIR_TTMETAL_SOURCE_DIR`. The nested build has StableHLO, OpModel,
  runtime tracing and debug enabled. The CI image is pinned by digest.
  TT-MLIR's dependency install selects nanobind 2.14.0 to match Metal.
  The aligned worker explicitly applies that build constraint on reconfigure.
  TT-XLA's PyTorch/XLA `ed8a445` and tt-lang wheel pins remain unchanged;
  generated tt-lang kernels still need runtime validation.
- The [new TT-NN pipeline](https://github.com/tenstorrent/tt-mlir/blob/7dfb85863cb481b0ff32476ad47ee984f671acff/include/ttmlir/Dialect/TTNN/Pipelines/TTNNPipelines.h#L595)
  sets matmul program configurations by default when memory layout analysis
  is off. At level 0 this happens without OpModel validation. DRAM-sharded
  matmul defaults off and requires memory layout analysis. No corresponding
  controls were found in the pinned PJRT frontend. Check effective IR before
  attributing differences to a frontend.
- The v1.10.8 release passed SHA-256 verification and returned PCI ID
  `1e52:b140`. Host capture, CSV export and allocation tools built against
  Tracy `9c3ca7e5`. The simulator and BRISC firmware hashes differ from the
  reference. The SoC and P150 descriptor hashes match. An offline test
  exercises the completion-order overlay and 13×10 mock grid against the
  new source. Tiny MLP inference recorded all eight dispatches with timing
  and NoC on both frontends. TT-XLA linked seven to source and identified one
  compiler-generated call. Crank eager linked all eight. Crank compiled and
  regional calls have no verified source links. Pool coverage remains unchecked.

## Fix audit

| Reference fix | Aligned status and required regression |
|---|---|
| TT-XLA 01 | Retain for the unchanged wheel. Check training `running_var` and gradients. |
| PyTorch/XLA 01 | Source builds only. Avoid double correction with the wheel. |
| TT-MLIR 01 | Candidate unchanged. Test scatter update ordering. |
| TT-MLIR 02 | Candidate unchanged. Test explicit and default convolution accumulation. |
| TT-MLIR 03 | Candidate unchanged. Test independent BatchNorm buffers. |
| TT-Metal 01 | Candidate unchanged. Test discontinuous reader indices. |
| TT-Metal 02 | Candidate unchanged. Test asymmetric block sharding. |
| TT-Metal 03 | Ported after 02. Test two-block cancellation, width sharding and depthwise mode. |
| TT-Metal 04 | Candidate unchanged. Test first maximum on tied pooling windows. |
| TT-Metal 05 | Candidate unchanged. Test singleton means and rounding. |
| Residual guard, layout safety | Still optional. The combined series applies to the aligned source trees. |
| Large filter gradient | Applies to the target TT-MLIR pin; keep optional pending the separate AlexNet investigation. |

No correction has been shown obsolete yet. A clean patch application does
not establish that a fix is needed. Run each [regression](../patches/fixes/README.md#reproducing-and-retiring-fixes)
against the pristine target and the corrected target. Preserve the reference
series independently. The [aligned candidate](../patches/candidates/aligned-cnn/README.md)
is excluded from the unmodified frontend comparison.

## Matched validation

Budget: **at most five new simulator captures**. The old full-trace campaign
`73db3593` supplies historical evidence. Its saved configuration still contains
a folding stage. Do not resume it for this check. Defer Crank, other sizes,
larger batches, timing and NoC sweeps.

1. Run the one-case [reference campaign](../benchmarks/campaigns/alignment-reference.json).
2. Run the same [aligned check](../benchmarks/campaigns/alignment-xla.json).
3. Only if the aligned check reproduces a statistics defect, repeat it once
   with the targeted candidate. Inspect the mismatch before proceeding.
4. Use the [64×64 ResNet-18 control](../benchmarks/presets/alignment-resnet18.json).
5. If justified, repeat that control with only the tested corrections.

Each capture uses BF16, HiFi4, FP32 accumulation, optimization level 0,
seed 7, batch 2, native backward and one measured step without warm-up.
Run one worker with strict CPU checks, no optional precision changes, no
device timing and no NoC. Stop if the reference cannot establish the
expected statistics or if a candidate fails a component check. Do not retry
an expected numerical mismatch automatically.

```sh
uv run tt-profile campaign validate benchmarks/campaigns/alignment-reference.json
uv run tt-profile campaign validate benchmarks/campaigns/alignment-xla.json
uv run tt-profile campaign run benchmarks/campaigns/alignment-reference.json --background
uv run tt-profile campaign status ID
uv run tt-profile campaign export ID --destination results.zip
uv run tt-profile archive --superseded --dry-run
```

Repeat the campaign command for `alignment-xla.json` after checking the
reference. The diagnostic adapts the [wheel regression](../patches/fixes/tt-xla/01-batch-norm-wheel.patch)
into one graph with two 32-channel BatchNorm layers. Each sees two values per
channel. The first sees `[1, 3]` with unit momentum. The second sees `[2, 6]`
with momentum 0.25 and epsilon 12 so its inverse standard deviation is
exactly representable and the input gradient is nonzero.

| Layer | Mean | Population variance | Saved inverse std. dev. (BF16) | Updated running variance |
|---|---:|---:|---:|---:|
| First | 2 | 1 | 1 | 2 |
| Second | 4 | 4 | 0.25 | 2.75 |

The Checks view and `reports/comparison.json` include both layers' normalized
outputs, saved means and inverse standard deviations, running buffers,
evaluation with the updated buffers, and gradients. `implied_variance` is
reconstructed on the host as `1 / invstd² − epsilon` after readback and
includes rounding of the saved value. `reference_first` and `actual_first`
show one example; all elements participate in the checks.

Check model and fixture hashes, fallbacks, `tt-profile compilation ID --json`
for peak RSS versus reservation and `tt-profile analyse ID` for compiler
evidence. A campaign can pause when its only capture has a mismatch.
These checks measure correctness; performance comparisons require separate
matched instrumentation. Keep the reference default pending broader validation.
