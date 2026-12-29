# TT-XLA and TT-Crank compiler alignment

**Decision: keep reference as the TT-XLA default.** Aligned TT-XLA and
TT-Crank share the same backend revisions and fixes. The original Blackhole
addition and Tiny MLP checks predate the shared series. Matched ResNet-18
measurements and CNN gradient checks are still required before promotion.

## Configurations

| Component | TT-XLA reference | TT-XLA aligned | TT-Crank aligned |
|---|---|---|---|
| Source lock | [reference](../revisions.lock) | [aligned](../revisions.aligned.lock) | [aligned](../revisions.aligned.lock) |
| TT-XLA base | `9570c9b7` | `9570c9b7` | — |
| TT-MLIR | `c282803f` | `7dfb8586` | `7dfb8586` |
| TT-Metal / TT-NN | `d04395ed` | `cffd1752` | `cffd1752` |
| Blackhole TT-Sim | 1.10.3 | 1.10.8 | 1.10.8 |
| Tracy | 0.13.3 | 0.14.1 | 0.14.1 |
| SFPI requested by Metal | 7.72.0 | 7.79.0 | 7.79.0 |
| Worker PyTorch | 2.11.0 | 2.11.0 | 2.10.0 |
| [Standard entries](../patches/fixes/series.json) | 21 | 9 backend + wheel adapter | 9 backend |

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

See [Crank setup and verification](crank.md#build-and-run) for the separate
PyTorch extension. Sources, virtual environments, compiler builds, Tracy tools and optional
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

The [component library](../patches/fixes/README.md) preserves both selections.
Offline `scripts/bootstrap.py --check` reproduced both existing TT-XLA
trees before and after consolidation and verified the new Crank build:

| Selection | TT-XLA | TT-MLIR | TT-Metal | PyTorch/XLA source |
|---|---|---|---|---|
| Reference | `f62bbc46521a` | `b2311a2ab396` | `bb88f3feaebb` | `5ee6d4255d1c` |
| Aligned | `450c5159095c` | `ed855b9814c7` | `868cd359174b` | wheel only |
| Crank | — | `ed855b9814c7` | `868cd359174b` | — |

The Crank build from experiment snapshot `47a99bfeab3c` passed offline
verification. Its TT-MLIR tree `6db993b31359`, TT-Metal tree `f0b2e57d3c08`
and Blackhole simulator SHA-256 `8432cd36f4d8…` match aligned TT-XLA.
The installations use separate native libraries and Python environments.

Of 21 reference fixes, seven are already selected on aligned TT-XLA,
eight more apply unchanged, three have [opt-in ports](#backend-ports), two have known aligned
regressions and one targets a source build absent from the aligned lock.
No complete upstream replacement was established. **Applies** means the
diff passed `git apply --cached --whitespace=error` individually in temporary
indexes on both the aligned pin and its standard tree. This checks source
compatibility only. The historical operator and layer results below cover
TT-XLA; shared source trees alone cannot establish Crank's numerical behaviour.

| Reference fix | Aligned disposition | Evidence and limits |
|---|---|---|
| PyTorch/XLA 01 · running variance | Source only | `ed8a445` source builds use this correction. The wheel uses TT-XLA 01. Apply the correction once. |
| TT-XLA 01 · wheel | Shared | Same pinned wheel. The two-layer check below covers `running_var` and gradients. |
| TT-XLA 02 · Tracy startup | Applies | Plugin still loads PJRT before setting the StableHLO flag. XLA only; fresh import with Tracy 0.14.1 unverified. |
| TT-MLIR 01 · scatter | Shared | Unpatched StableHLO conversion missed leading and interleaved permutations. `scatter_op.mlir` passed with 01 alone. Crank starts at TTIR. |
| TT-MLIR 02 · FP32 convolution | Exclude | Control omitted L1 accumulation. All eight `conv2d*.mlir` tests passed with 02, including explicit disable, but the block gained two mask errors. |
| TT-MLIR 03 · BatchNorm | Shared | Runtime IR verified separate writable statistics buffers. |
| TT-MLIR 04 · SDPA | Candidate | The op lacks a compute config and the runtime passes `std::nullopt`. The port drops the patch-context dependency on rejected convolution arithmetic. |
| TT-MLIR 05 · residual guard | Applies | `ConvAddBias` still accepts a matching dynamic shape without checking parameter provenance. Check dynamic adds and constant folds. |
| TT-MLIR 06 · BF16 round trip | Applies | TTIR's conservative folding is conditional. TTNN still merges casts. Check narrowing and lossless widening in both dialects. |
| TT-MLIR 07 · readback | Applies | The tilize workaround leaves unaligned sharded untilize to host uncovered. Check partial widths and aligned controls. |
| TT-MLIR 08 · shard grid | Applies | Metal provides `can_shape_fits_shard_grid`; the reshard query lacks the early rejection. Check both grid axes and subsequent valid queries. |
| TT-MLIR 09 · Conv2d padding | Candidate | `toGeluVariant` changed the insertion context. Lowering already swaps bottom and left; queries still repeat the swap via `reorderPool2dPadding`. |
| TT-MLIR 10 · halo capacity | Applies | No corresponding batch split found in TTIR decomposition. Check the halo limit, single-image control and [filter gradient](optimisations.md#sliced-convolution-verification). |
| TT-Metal 01 · reader | Shared | Reader pages needed 132 and 68 bytes with 64 reserved. Both tests passed with 01 alone. |
| TT-Metal 02 · block count | Shared | With 01 alone, 81,920/131,072 asymmetric convolution values were wrong. Adding 02 fixed all of them. |
| TT-Metal 03 · partial sums | Exclude | Factory and kernel hunks conflict even after 02. The [archived port](../patches/archive/candidates/aligned-conv-partials/README.md) fixed three cancellation failures and passed asymmetric, depthwise and live L1 checks, but introduced five block mask errors. |
| TT-Metal 04 · pool ties | Shared | `test_maxpool_first_maximum` went from 0/3 to 3/3. Values and indices matched exactly at widths 3, 5 and 7. |
| TT-Metal 05 · singleton mean | Shared, adapted context | Original applies on the clean pin but conflicts after the variance helper. The shorter context yields the same reference tree. BF16 midpoint and FP32 running-variance controls passed. [Input-gradient mismatch remains](optimisations.md#aligned-singleton-batchnorm). |
| TT-Metal 06 · matmul tiles | Applies | The auto-picker still divides by per-core counts clamped to `Mt` and `Nt`. Check empty tile counts and valid tiled controls. |
| TT-Metal 07 · reduction shards | Candidate | Reduce H checks L1 residency and supports H slicing. Its local writer still assumes matching owners. The port keeps those upstream checks and preserves padded rank-one views. |
| TT-Metal 08 · sliced packing | Applies | `padded_slice` still outputs row-major shards. Conv2d weight preparation retains the original input layout for multiple slices. Check the [one-hot control](../patches/fixes/tt-metal/tests/test_conv_halo_single.py). |

The three additional aligned entries are [TT-MLIR saved statistics](../patches/fixes/tt-mlir/04-save-population-variance/README.md),
its [TT-Metal population variance helper](../patches/fixes/tt-metal/01-save-population-variance/README.md)
and the [projection regression](../patches/fixes/tt-metal/03-test-projection-gradient/README.md).
The first two distinguish StableHLO saved statistics from upstream's sample
correction for running variance. The third adds tests only. The aligned
series keeps native convolution packing selection and partial storage.

The [original aligned CNN checks](../patches/archive/candidates/aligned-cnn/README.md) used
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

## Backend ports

The [three candidates](../patches/candidates/README.md) apply individually
to the verified TT-MLIR and TT-Metal trees on both frontends. Workbench
selects optional sets on aligned TT-XLA only. The [host regression](../tests/test_backend_ports.py)
checks this boundary and preserves the reference regressions. Each port was
tested independently on [experiment snapshot](campaigns.md#isolated-execution)
`06425f1523ef`. The Transformer pair also uses `attention-permute` in both
builds to trigger fusion. No standard selection changed.

| Candidate | Correctness | Performance and memory | Recommendation |
|---|---|---|---|
| [SDPA precision](../patches/candidates/sdpa-precision-config/README.md) | Simple Transformer inference passes. The fused dispatch changed from HiFi2 without FP32 to the requested HiFi4/FP32. | 40 calls and 270,336 B tracked peak unchanged. No timing. | Recommend promotion for fused inference. No training or Crank device claim. |
| [Conv2d padding](../patches/candidates/conv-padding-queries/README.md) | Blackhole mock 4/5 → 5/5. Level 2 ResNet-18 stride-2 convolution recovered backward and passed strict CPU checks. Both gradients matched the level 1 control exactly. | 37 calls, 204,601,160 B tracked peak at level 2. No timing; failed control. | Recommend promotion for query geometry. Other grid overflows remain possible. |
| [Height reduction](../patches/candidates/reduce-height-ownership/README.md) | TT-Sim 12/36 → 36/36. Strict classifier training passes; 865 bias-gradient errors resolved, no others changed. | 33 calls and 50,890,704 B tracked peak unchanged. No timing. | Recommend promotion for the verified aligned TT-NN paths, pending approval. Cross-grid routing verified at operator level only. |

## Shared backend verification

Experiment snapshot `47a99bfeab3c` includes reviewed local changes at
`cbb249e`. Blackhole TT-Sim v1.10.8, compiled level 0, BF16, seed 7,
one cold step, one worker, no optional patches, timing or NoC. Each suite
starts with a Blackhole addition. The projection checks width-sharded
convolution inference. Tiny MLP checks the output, input gradient and four
parameter gradients with native backward. Neither covers CNN backward.

| Frontend · suite | Workload | Strict CPU | Output relative L2 | Dispatches | Tracked peak live B | Host peak / reserved GiB |
|---|---|---|---:|---:|---:|---:|
| XLA · `aea36e13` | ResNet-18 projection 1×256×4×4 | Pass | 0.402% | 9 | 1,130,508 | 0.76 / 6 |
| Crank · `93b2f58a` | ResNet-18 projection 1×256×4×4 | Pass | 0.402% | 9 | 1,646,604 | 0.56 / 6 |
| XLA · `aea36e13` | Tiny MLP 1×32 training | Pass | 0.191% | 27 | 63,296 | 0.78 / 3 |
| Crank · `93b2f58a` | Tiny MLP 1×32 training | Pass | 0.077% | 19 | 47,104 | 0.55 / 3 |

XLA Performance build `b3e18466ae22` and Crank build `21fb95fddee0`
used identical model, fixture and CPU hashes per workload. Both recorded
zero fallbacks and no source changes. Crank recorded no graph breaks.
HiFi4 and FP32 accumulation were visible on all dispatches reporting
precision (5 XLA, 7 Crank). Crank's TTNN IR contained one convolution,
two linear operations and four backward matmuls. Dispatch counts alone
cannot establish a speed difference.

`tt-profile compare` matched projection output, both MLP bias gradients
and `x.grad` exactly between frontends. MLP output and both weight gradients
differed by at most 0.00390625. All seven tensors passed the direct comparison
and strict CPU checks. Against CPU, parameter gradient cosine / norm ratio
was 0.99999969 / 0.999996 for XLA and 0.99999971 / 1.000075 for Crank.
Both had zero sign disagreements and a worst gradient relative L2 of
0.279% on `x.grad`. These checks verify integration on the two paths;
they do not isolate individual fixes or establish training convergence.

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
