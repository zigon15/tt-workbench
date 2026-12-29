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
| Standard corrections | [reference series](../patches/fixes/README.md) | [aligned series](../patches/fixes/aligned/README.md) | none |

Use **New run → TT-Sim → Frontend → Compiler stack**. TT-XLA defaults to
Reference. Crank uses Aligned. CPU runs have no stack setting. Keep each
suite and campaign on one TT frontend and stack. Runs without a stack field
keep their historical defaults.

## Reproduce

Use the [Ubuntu/Podman prerequisites](setup.md#ubuntu-2404-source-build).
To bootstrap from a [frozen revision](campaigns.md#isolated-execution), replace
the two bootstrap commands with `uv run tt-profile workspace init --stack aligned`.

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
and `output/toolchains/`. These paths are relative to the active compiler
installation. Use separate writable builds even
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
| TT-MLIR 01 | The unpatched compiler missed the leading and interleaved permutations. With 01 alone, `scatter_op.mlir` passed. |
| TT-MLIR 02 | The control omitted L1 accumulation with FP32 destinations. With 02 alone, all eight `conv2d*.mlir` files passed, including explicit disable. |
| TT-MLIR 03 | Standard with [aligned saved statistics](../patches/fixes/aligned/tt-mlir/04-save-population-variance/README.md). Separate buffers verified in runtime IR. |
| TT-MLIR 04 | Reference only. The aligned SDPA schema also lacks a compute configuration. No aligned port or device verification. |
| TT-MLIR 05–06 | Reference only. Dynamic residual fusion and BF16 narrowing still require separate verification on aligned pins. |
| TT-MLIR 07–08 | Reference only. The original readback and grid guards applied alongside `aligned-cnn`; aligned device validation is outstanding. |
| TT-Metal 01 | Unpatched reader pages needed 132 and 68 bytes with 64 reserved. Both tests passed with 01 alone. |
| TT-Metal 02 | With 01 alone, 81,920/131,072 asymmetric convolution values were wrong. Adding 02 fixed all of them. |
| TT-Metal 03 | With 01+02 all three cancellation cases failed, including width sharding. Adding 03 passed all three and the asymmetric case. BF16 depthwise with FP32 accumulation passed before and after. The [archived port](../patches/archive/candidates/aligned-conv-partials/README.md) also passed the live L1 check. |
| TT-Metal 04 | `test_maxpool_first_maximum` went from 0/3 to 3/3 with 04 alone. Values and indices matched exactly for widths 3, 5 and 7. |
| TT-Metal 05 | With 05 alone, `test_batch_norm_spatial_singleton_midpoints` corrected the failing BF16 mean. The FP32 `test_batch_norm_running_var_bessel_correction` control passed. |
| TT-Metal 06 | Reference only. The former matmul candidate applied on aligned pins; device behaviour remains unverified. |
| TT-Metal 07 | Reference only. Sharded reduction routing and rank-one padding have no aligned validation. |
| Large filter gradient | The [fixed-shape rewrite](../patches/archive/candidates/large-filter-gradient/README.md) is archived. [Reference TT-MLIR 10 and TT-Metal 08](optimisations.md#sliced-convolution-verification) address capacity and packing. Aligned behaviour is unverified. |

The [original aligned CNN checks](../patches/candidates/aligned-cnn/README.md) used
the [reference regressions](../patches/fixes/README.md#reproducing-and-retiring-fixes)
and the adapted Metal 03 test. The unpatched build failed all ten TT-NN
cases. Reader sizing masked the block and two-block cancellation defects;
the incremental builds above isolated them on Blackhole TT-Sim.
The independent compiler tests used `ttmlir-opt` and FileCheck. These are
operator checks, without device timing or host memory reservations. They do
not establish the correctness or cost of the complete CNN set.

The [isolated layers](optimisations.md#aligned-cnn-layers) cover native
gradients, dispatches, cycles and memory. Pooling and upsampling reproduced
the defects. The projection is an unaffected reader control.

## Matched validation

The [aligned check](../benchmarks/campaigns/alignment-xla.json) compares
native backward against eager CPU in one step without warm-up. The
[preset](../benchmarks/presets/alignment-batchnorm.json) uses BF16, HiFi4,
FP32 accumulation, optimisation level 0, seed 7 and one worker. Device timing,
NoC and optional patches are off. The [matched comparison](optimisations.md#aligned-batchnorm)
predates promotion. The current preset includes the corrections automatically.

The diagnostic adapts the [wheel regression](../patches/fixes/tt-xla/01-batch-norm-wheel/README.md)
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

## Aligned candidate decisions

Scope: aligned TT-XLA only. See the
[operator audit](#fix-audit), [BatchNorm statistics](optimisations.md#aligned-batchnorm),
[layer measurements](optimisations.md#aligned-cnn-layers) and
[block attribution](optimisations.md#aligned-resnet-18-block), [convolution
isolation](optimisations.md#aligned-convolution-isolation) and [timing](optimisations.md#recovered-projection-timing). All recorded
host peaks stayed within reservations. Operator-only costs are unmeasured.

| Candidate | Correctness and limitation | Performance and memory | Recommendation |
|---|---|---|---|
| `aligned-batchnorm` | **Pass** on saved statistics and isolated layer. Block masks match the failing control exactly. | Layer −1.08% cycles, tracked peak unchanged. Shared copies untimed. | Standard for saved statistics and isolation. No block-wide correctness claim. |
| `aligned-bn-buffers` | **Pass** on shared-buffer lowering; included in `aligned-batchnorm`. | Four private buffers on the block; separate cost unknown. | Standard within BatchNorm. |
| `aligned-pool-ties` | **Pass** on indices and input gradient. No parameters. | 133,265.5 cycles, 2,549,312 live bytes; failed control. | Standard for Blackhole indexed pooling. |
| `aligned-scatter` | **Pass** on window ordering and exact upsampling gradient. No parameters. | 873,708 cycles, 5,500,224 live bytes; failed control. | Standard for scatter ordering. |
| `aligned-conv-reader` | **Pass** on reader widths 1 and 2 and the recovered 4×4 projection. | 2,101,372.5 cycles; failed control. Larger L1 bound can affect sharding. | Standard for reader sizing. |
| `aligned-conv-blocks` | **Pass** on asymmetric operator and [packed projection gradients](optimisations.md#packed-projection-gradients). Block mismatch pre-existing, all 16 tensors identical. | Unchanged projection span and tracked peak with packing off. Enabled cost unmeasured. | Standard for block counting, retaining native packing settings. |
| `aligned-conv-partials` | **Pass** on projection, cancellation, depthwise and L1 tests. **Regression** on block: five new mask errors. | +0.074% projection cycles; FP32 spill storage can increase L1. | Archived. |
| `aligned-conv-fp32` | **Regression**: alone reproduces the two new mask errors. | Unchanged dispatch count and tracked peak; untimed. | Archived. |
| `aligned-batch-mean` | **Pre-existing mismatch** on [singleton input gradients](optimisations.md#aligned-singleton-batchnorm). Two seeds, 63 resolved positions, none new or worse. Spatial control and two-layer checks pass. | Two-layer diagnostic −4.86% cycles, tracked peak unchanged. Failing layer untimed. | Standard for BF16 singleton mean rounding. Input gradients remain open. |
| Combined preset | **Regression**: two new final ReLU mask errors despite lower overall errors. | Six more dispatches, tracked peak unchanged, untimed. | Hold the combination. |
