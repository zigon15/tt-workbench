# TT-XLA and TT-Crank compiler alignment

TT-XLA defaults to Reference. Aligned TT-XLA and TT-Crank share backend pins and fixes. Keep each suite on one frontend and stack. Compare each frontend against its own control: worker PyTorch, frontend lowering and execution mode differ.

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
| [Named fixes](../patches/fixes/README.md) | 19 | 32 | 31 |
| [Manifest entries](../patches/fixes/series.json) | 21 | 35 backend + wheel adapter | 35 backend |

The [original Crank fixes](crank.md#candidate-decisions) and the [level 2 fixes](crank.md#level-2-scatter-and-compiler-queries) include seven Crank-only changes and four shared fixes: cast truncation, BF16 rounding, scatter output validation and transposed convolution queries. Reference TT-XLA retains its original series.

## Reproduce

Follow [isolated setup](setup.md#isolated-stack) with `--stack aligned` for XLA or use the [Crank extension](crank.md#build-and-run). XLA requires StableHLO and PJRT. Crank has a separate native extension and virtual environment. Keep writable builds separate in `output/stacks/{aligned,crank}/`. Podman maps relocated XLA sources to the original CMake path; keep Crank at its build path.

`bash scripts/stack.sh --aligned configure` checks both CMake configurations. `uv run tt-profile build stack --stack aligned` rebuilds XLA (`JOBS`, `ALIGNED_BUILD_MEMORY`, defaults four jobs and 16 GiB). Both workers verify loaded libraries and require the same TT-Sim release binary.

## Compatibility findings

- The TT-MLIR change spans 192 commits. LLVM `4efe170d`, StableHLO `0a4440a5` and Shardy `edfd6730` are unchanged. The main runtime API headers inspected are unchanged. TT-NN FlatBuffer schemas changed, including control flow, transformer and TTML operations. Rebuild binaries from source.
- Both CMake configurations succeeded with `TTMLIR_SOURCE_DIR_OVERRIDE` and `TTMLIR_TTMETAL_SOURCE_DIR`. The nested build has StableHLO, OpModel, runtime tracing and debug enabled. The CI image is pinned by digest. TT-MLIR's dependency install selects nanobind 2.14.0 to match Metal. The aligned worker explicitly applies that build constraint on reconfigure. TT-XLA's PyTorch/XLA `ed8a445` and tt-lang wheel pins remain unchanged; generated tt-lang kernels still need runtime validation.
- The [new TT-NN pipeline](https://github.com/tenstorrent/tt-mlir/blob/7dfb85863cb481b0ff32476ad47ee984f671acff/include/ttmlir/Dialect/TTNN/Pipelines/TTNNPipelines.h#L595) sets matmul program configurations by default when memory layout analysis is off. At level 0 this happens without OpModel validation. DRAM-sharded matmul defaults off and requires memory layout analysis. No corresponding controls were found in the pinned PJRT frontend. Check effective IR before attributing differences to a frontend.

- TT-Sim and BRISC firmware hashes differ across stacks; SoC and P150 descriptor hashes match. The [mock grid override](setup.md#compatibility) preserves the 13×10 geometry. Tiny MLP inference timed all eight calls with NoC on both frontends. XLA attributed seven to source and identified one generated call. Crank eager attributed eight; compiled and regional source links remain unverified.

With the verified descriptor prepared at level 0, aligned TT-XLA `c114c44a` (snapshot `db6d5ebfa876`, standard build `3c9c11aa5bc3`) reproduced the forward and backward runtime IR and all ten tensors from Tiny MLP `7632562a` and AlexNet input filter `cdf00abf` exactly. One cold native BF16 step at HiFi4/FP32, seed 7, no timing. Neither workload issued mock dispatches or used CPU fallback. Tiny MLP passed 6/6 CPU checks in 27 calls; its historical control used four workers versus one here. The filter retained the [known weight mismatch](model-correctness.md#input-convolution-checks) in 63 calls. Tracked peaks stayed at 640,256 and 46,135,228 bytes respectively. Peak host RSS was 0.78/3 and 0.92/10.47 GiB reserved. The [native halo check](../patches/candidates/aligned-native-halo/README.md#level-0-grid-validation) exercises a level 0 pass that opens the mock.

## Fix audit

The [manifest](../patches/fixes/series.json) defines the ordered selections. Of 21 reference entries, 14 are shared, four apply without being selected, two regress on aligned and one is source-only. Apply the running-variance correction once. No complete upstream replacement was identified.

| Reference fix | Aligned disposition | Evidence and limits |
|---|---|---|
| PyTorch/XLA 01 · running variance | Source only | `ed8a445` source builds use this correction. The wheel uses TT-XLA 01. Apply the correction once. |
| TT-XLA 01 · wheel | Shared | Same pinned wheel. The two-layer check below covers `running_var` and gradients. |
| TT-XLA 02 · Tracy startup | Applies | Plugin still loads PJRT before setting the StableHLO flag. XLA only; fresh import with Tracy 0.14.1 unverified. |
| TT-MLIR 01 · scatter | Shared | Unpatched StableHLO conversion missed leading and interleaved permutations. `scatter_op.mlir` passed with 01 alone. Crank starts at TTIR. |
| TT-MLIR 02 · FP32 convolution | Exclude | Control omitted L1 accumulation. All eight `conv2d*.mlir` tests passed with 02, including explicit disable, but the block gained two mask errors. |
| TT-MLIR 03 · BatchNorm | Shared | Runtime IR verified separate writable statistics buffers. |
| TT-MLIR 04 · SDPA | Shared | Carries compute config to TT-NN without enabling rejected convolution arithmetic. |
| TT-MLIR 05 · residual guard | Applies | `ConvAddBias` still accepts a matching dynamic shape without checking parameter provenance. Check dynamic adds and constant folds. |
| TT-MLIR 06 · BF16 round trip | Shared | TTIR's conservative folding is conditional. TTNN also merges casts. [Crank BatchNorm](crank.md#batchnorm-saved-statistics) exposed the loss of rounding. |
| TT-MLIR 07 · readback | [Shared](../patches/fixes/sharded-readback/README.md) | Three CNN backward paths recovered at widths 8 and 16. All tensors match level 1. |
| TT-MLIR 08 · shard grid | Applies | Metal provides `can_shape_fits_shard_grid`; the reshard query lacks the early rejection. Check both grid axes and subsequent valid queries. |
| TT-MLIR 09 · Conv2d padding | Shared | Query geometry matches the runtime without repeating the bottom/left swap. |
| TT-MLIR 10 · halo capacity | [Shared](../patches/fixes/conv-halo-capacity/README.md) | ResNet-18 224×224 backward recovered. Requires sliced packing for the tested DRAM path. |
| TT-Metal 01 · reader | Shared | Reader pages needed 132 and 68 bytes with 64 reserved. Both tests passed with 01 alone. |
| TT-Metal 02 · block count | Shared | With 01 alone, 81,920/131,072 asymmetric convolution values were wrong. Adding 02 fixed all of them. |
| TT-Metal 03 · partial sums | Exclude | Factory and kernel hunks conflict even after 02. The [archived port](../patches/archive/candidates/aligned-conv-partials/README.md) fixed three cancellation failures and passed asymmetric, depthwise and live L1 checks, but introduced five block mask errors. |
| TT-Metal 04 · pool ties | Shared | `test_maxpool_first_maximum` went from 0/3 to 3/3. Values and indices matched exactly at widths 3, 5 and 7. |
| TT-Metal 05 · singleton mean | Shared, adapted context | Original applies on the clean pin but conflicts after the variance helper. The shorter context yields the same reference tree. BF16 midpoint and FP32 running-variance controls passed. [Input-gradient mismatch remains](operator-results.md#aligned-singleton-batchnorm). |
| TT-Metal 06 · matmul tiles | [Shared](../patches/fixes/matmul-tiles/README.md) | Empty M and N tiles rejected; AlexNet levels 1 and 2 recovered. |
| TT-Metal 07 · reduction shards | Shared | Local writes require matching tile ownership. The port keeps L1 and split-height checks and preserves rank-one padding. |
| TT-Metal 08 · sliced packing | [Shared](../patches/fixes/conv-sliced-weight-packing/README.md) | Weight preparation now matches row-major slices. All 6,493 one-hot errors resolved. |

## Backend ports

The aligned ports are standard on both frontends. Isolated XLA checks used `06425f1523ef`; [shared backend verification](#shared-backend-verification) tests integration separately.

| Fix | Correctness | Performance and memory | Promotion scope |
|---|---|---|---|
| [SDPA precision](../patches/fixes/sdpa-config/README.md#fused-transformer-inference) | Simple Transformer inference passes. The fused dispatch changed from HiFi2 without FP32 to the requested HiFi4/FP32. | 40 calls and 270,336 B tracked peak unchanged. No timing. | Fused inference. No training or Crank device claim. |
| [Conv2d padding](../patches/fixes/conv-padding-order/README.md#aligned-validation) | Blackhole mock 4/5 → 5/5. Level 2 ResNet-18 stride-2 convolution recovered backward and passed strict CPU checks. Both gradients matched the level 1 control exactly. | 37 calls, 204,601,160 B tracked peak at level 2. No timing; failed control. | Conv2d query geometry. Other grid overflows remain possible. |
| [Height reduction](../patches/fixes/reduction-shards/README.md#aligned-operator-validation) | TT-Sim 12/36 → 36/36. Strict classifier training passes; 865 bias-gradient errors resolved, no others changed. | 33 calls and 50,890,704 B tracked peak unchanged. No timing. | TT-NN height reduction and rank-one views. Cross-grid routing verified at operator level only. |

## Transpose fix promotion

[Transpose fixes](../patches/fixes/README.md#aligned-transpose-fixes) reproduced the `085c8084` TT-MLIR tree `b7cf47dbe56d`. The Metal tree differs only by the [DRAM test fixture](../patches/fixes/conv-transpose-shard-consistency/tt-metal/02-test-dram-config.patch). The three [reader guards](operator-results.md#sharded-matmul-readers) from `4ebff851` produced Metal tree `a363ddba4f99` on both aligned builds.

## Layout and filter promotion

TT-Metal 06, TT-MLIR 07, TT-MLIR 10 and TT-Metal 08 use reference patch bytes in the order tested by `f9246e30` and `077d3928`. Both aligned stacks reproduced TT-MLIR `949393734a9a` and TT-Metal `08b68be55901`. See [layout](operator-results.md#aligned-layout-recovery) and [filter checks](operator-results.md#aligned-input-filters).

## Shared backend verification

Experiment snapshot `47a99bfeab3c` includes reviewed local changes at `cbb249e`. Blackhole TT-Sim v1.10.8, compiled level 0, BF16, seed 7, one cold step, one worker, no optional patches, timing or NoC. Each suite starts with a Blackhole addition. The projection checks width-sharded convolution inference. Tiny MLP checks the output, input gradient and four parameter gradients with native backward. Neither covers CNN backward.

| Frontend · suite | Workload | Strict CPU | Output relative L2 | Dispatches | Tracked peak live B | Host peak / reserved GiB |
|---|---|---|---:|---:|---:|---:|
| XLA · `aea36e13` | ResNet-18 projection 1×256×4×4 | Pass | 0.402% | 9 | 1,130,508 | 0.76 / 6 |
| Crank · `93b2f58a` | ResNet-18 projection 1×256×4×4 | Pass | 0.402% | 9 | 1,646,604 | 0.56 / 6 |
| XLA · `aea36e13` | Tiny MLP 1×32 training | Pass | 0.191% | 27 | 63,296 | 0.78 / 3 |
| Crank · `93b2f58a` | Tiny MLP 1×32 training | Pass | 0.077% | 19 | 47,104 | 0.55 / 3 |

XLA Performance `b3e18466ae22` and Crank `21fb95fddee0` shared model, fixture and CPU hashes. All seven tensors passed direct and CPU comparisons without fallbacks. Projection output, bias gradients and MLP input gradient matched exactly; MLP output and weight gradients differed by at most 0.00390625. Parameter gradient cosine against CPU was 0.99999969 for XLA and 0.99999971 for Crank.

## Matched validation

The [aligned check](../benchmarks/campaigns/alignment-xla.json) compares native backward against eager CPU in one step without warm-up. The [preset](../benchmarks/presets/alignment-batchnorm.json) uses BF16, HiFi4, FP32 accumulation, optimisation level 0, seed 7 and one worker. Device timing, NoC and optional patches are off. The [matched comparison](operator-results.md#aligned-batchnorm) predates promotion. The current preset includes the corrections automatically.

The diagnostic adapts the [wheel regression](../patches/fixes/batch-norm-running-var/README.md) into one graph with two 32-channel BatchNorm layers. Each sees two values per channel. The first sees `[1, 3]` with unit momentum. The second sees `[2, 6]` with momentum 0.25 and epsilon 12 so its inverse standard deviation is exactly representable and the input gradient is nonzero.

| Layer | Mean | Population variance | Saved inverse std. dev. (BF16) | Updated running variance |
|---|---:|---:|---:|---:|
| First | 2 | 1 | 1 | 2 |
| Second | 4 | 4 | 0.25 | 2.75 |

The Checks view and `reports/comparison.json` include both layers' normalized outputs, saved means and inverse standard deviations, running buffers, evaluation with the updated buffers, and gradients. `implied_variance` is reconstructed on the host as `1 / invstd² − epsilon` after readback and includes rounding of the saved value. `reference_first` and `actual_first` show one example; all elements participate in the checks.

## Aligned candidate decisions

Historical aligned XLA selections. The [layer checks](operator-results.md#aligned-cnn-layers), [block probes](operator-results.md#aligned-resnet-18-block) and [convolution isolation](operator-results.md#aligned-convolution-isolation) separate operator correctness from whole-block regression.

| Candidate | Correctness and limitation | Performance and memory | Recommendation |
|---|---|---|---|
| `aligned-batchnorm` | **Pass** on saved statistics and isolated layer. Block masks match the failing control exactly. | Layer −1.08% cycles, tracked peak unchanged. Shared copies untimed. | Standard for saved statistics and isolation. No block-wide correctness claim. |
| `aligned-bn-buffers` | **Pass** on shared-buffer lowering; included in `aligned-batchnorm`. | Four private buffers on the block; separate cost unknown. | Standard within BatchNorm. |
| `aligned-pool-ties` | **Pass** on indices and input gradient. No parameters. | 133,265.5 cycles, 2,549,312 live bytes; failed control. | Standard for Blackhole indexed pooling. |
| `aligned-scatter` | **Pass** on window ordering and exact upsampling gradient. No parameters. | 873,708 cycles, 5,500,224 live bytes; failed control. | Standard for scatter ordering. |
| `aligned-conv-reader` | **Pass** on reader widths 1 and 2 and the recovered 4×4 projection. | 2,101,372.5 cycles; failed control. Larger L1 bound can affect sharding. | Standard for reader sizing. |
| `aligned-conv-blocks` | **Pass** on asymmetric operator and [packed projection gradients](operator-results.md#packed-projection-gradients). Block mismatch pre-existing, all 16 tensors identical. | Unchanged projection span and tracked peak with packing off. Enabled cost unmeasured. | Standard for block counting, retaining native packing settings. |
| `aligned-conv-partials` | **Pass** on projection, cancellation, depthwise and L1 tests. **Regression** on block: five new mask errors. | +0.074% projection cycles; FP32 spill storage can increase L1. | Archived. |
| `aligned-conv-fp32` | **Regression**: alone reproduces the two new mask errors. | Unchanged dispatch count and tracked peak; untimed. | Archived. |
| `aligned-batch-mean` | **Pre-existing mismatch** on [singleton input gradients](operator-results.md#aligned-singleton-batchnorm). Two seeds, 63 resolved positions, none new or worse. Spatial control and two-layer checks pass. | Two-layer diagnostic −4.86% cycles, tracked peak unchanged. Failing layer untimed. | Standard for BF16 singleton mean rounding. See [accepted scope](known_issues.md#accepted). |
| Combined preset | **Regression**: two new final ReLU mask errors despite lower overall errors. | Six more dispatches, tracked peak unchanged, untimed. | Hold the combination. |
