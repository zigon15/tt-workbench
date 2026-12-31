# Model correctness · Blackhole TT-Sim

This report preserves strict results. See [known issues](known_issues.md) for accepted and deferred findings and [notes](../notes.md) for active work.

## Aligned baseline · 39fc875

Campaigns `3dfeeecc` (XLA Performance) and `ccebdb61` (compiled Crank) ran all eight default-size models at levels 0–2. Each used one cold BF16 step, seed 7, standard fixes and no timing. All 96 executed without CPU fallbacks. All 48 inference checks passed. In each of the six training suites, Tiny MLP, Simple Transformer and ViT passed strict CPU checks. The three small CNNs, AlexNet and ResNet-18 had strict mismatches. See the separate [timed baseline](optimisations.md#aligned-performance-baseline).

| Frontend | L0 suite | L1 suite | L2 suite |
|---|---|---|---|
| XLA | `7632562a` | `f4642c5d` | `14de9d61` |
| Crank | `d1c67748` | `b5d7fd92` | `baaf0de2` |

## Interpreting BF16 agreement

The [three small CNNs](#small-cnn-gradients) retain good gradient direction and magnitude despite local numerical differences. Earlier [level 2 Tune checks](#tune-level-2-training-verification) exposed an encoder-decoder backward failure on Crank. The [promoted fixes](crank.md#level-2-scatter-and-compiler-queries) restored the same outputs and gradients as aligned XLA in a targeted check.

Magnitude alone can hide a large change in the update. For gradient norm ratio `r` and cosine `c`, relative L2 is `sqrt(1 + r² − 2rc)`. At equal norms, cosine 0.9995 gives about 3% relative error; 0.81 gives about 62%. [ResNet-18](#resnet-18-resolution-checks) reaches the latter range at 64×64. [AlexNet](#alexnet-training) has a high overall cosine but weaker first-layer gradients. BF16 rounding can change activation masks and amplify small errors. A single backward step cannot establish that those changes are harmless during training.

## Tune level 2 training verification

The [Tune workload list](../benchmarks/presets/tune.json) on `f80ce36`, clean snapshot `092f3189d5a7`, uses the [promoted fixes](crank.md#candidate-decisions) on both aligned frontends. TT-MLIR `fd287bf7f279`, TT-Metal `d30a3538c186`, Blackhole TT-Sim v1.10.8. One compiled native training step, seed 7, BF16, HiFi4, FP32 accumulation, one worker, no warm-up, device timing, NoC or optional patches. These are correctness checks with fixed weights. Strict counts include the output, parameter gradients and input gradient.

### Aligned XLA

`f325d96a` (Performance executor, build `34e81c63b07b`) completed all six models with zero fallbacks and the requested precision on all 159 applicable calls. `tt-profile compare` found **141/141 tensors identical** to the previous level 2 checks: `1e399f76` for Tiny MLP and both small CNNs, `4ebff851` for both Transformers and `8030b965` for ResNet-18. The fixtures and CPU tensors matched. These are numerical comparisons; `1e399f76` had a different worker cap.

| Workload | Strict CPU | Parameter cosine / norm ratio | Weakest cosine | Host RSS GiB / reserved |
|---|---:|---:|---:|---:|
| Tiny MLP 128 | 6/6 | 0.999999 / 1.000008 | 0.999999 | 0.77 / 3 |
| Residual CNN 16×16 | 3/4 | 0.999979 / 1.000016 | 0.999973 | 0.81 / 5 |
| Simple Transformer 32×64 | 20/20 | 0.999965 / 0.998683 | 0.999756 | 0.86 / 4 |
| Encoder-decoder 32×32 | 3/8 | 0.999659 / 0.999914 | 0.998390 | 0.94 / 5 |
| ViT 32×32 | 39/39 | 0.999982 / 0.996650 | 0.999551 | 1.05 / 4 |
| ResNet-18 64×64 | 1/64 | 0.853838 / 0.989010 | 0.794766 | 10.01 / 31.04 |

Three models pass strictly. The [small CNNs](#small-cnn-gradients) retain sound direction and magnitude. [ResNet-18](#resnet-18-resolution-checks) still fails gradient quality. All three strict mismatches are pre-existing.

### Compiled Crank

`f85c4f53` (build `aaadb66265fa`) completed all six models without fallbacks. Every forward output passed CPU checks. Three models passed all strict checks and four passed gradient quality. Residual CNN matches the XLA tensors exactly, including the pre-existing discrepancy.

| Workload | Strict CPU | Parameter cosine / norm ratio | Weakest cosine | Host RSS GiB / reserved |
|---|---:|---:|---:|---:|
| Tiny MLP 128 | 6/6 | 0.999999 / 1.000113 | 0.999999 | 0.57 / 3 |
| Residual CNN 16×16 | 3/4 | 0.999979 / 1.000016 | 0.999973 | 0.60 / 5 |
| Simple Transformer 32×64 | 20/20 | 0.999984 / 0.998951 | 0.999944 | 0.64 / 4 |
| Encoder-decoder 32×32 | 3/8 | 0.465792 / 0.868625 | −0.128298 | 0.65 / 5 |
| ViT 32×32 | 39/39 | 0.999989 / 0.999081 | 0.999551 | 0.81 / 4 |
| ResNet-18 64×64 | 2/64 | 0.869345 / 0.987856 | 0.773173 | 9.48 / 31.20 |

All 12 Crank graph records specify level 2 and HiFi4/FP32. The trace reader could not identify compiler mock meshes from the worker logs. Eight backward convolution records on mesh 9 show FP32 disabled (one encoder-decoder, seven ResNet-18). All corresponding mesh 1 records and TTNN IR request FP32. The extra records look like compiler queries; their origin is unconfirmed. Avoid using these traces for dispatch totals or inferring a precision change from the mixed records.

### Direct frontend comparison

`tt-profile compare` used XLA as the reference. Model, fixture and CPU tensor hashes matched in every pair. All six forward tensors passed between frontends. Agreement between frontends does not imply CPU agreement, particularly for ResNet-18.

| Workload | Output relative L2 | Parameter cosine / norm ratio | Tensors within limits |
|---|---:|---:|---:|
| Tiny MLP | 0.1215% | 1.000000 / 1.000106 | 6/6 |
| Residual CNN | Exact | 1 / 1 | 4/4 |
| Simple Transformer | 0.3455% | 0.999973 / 1.000269 | 20/20 |
| Encoder-decoder | Exact | 0.466884 / 0.868699 | 3/8 |
| ViT | 0.6426% | 0.999989 / 1.002439 | 39/39 |
| ResNet-18 | 3.7920% | 0.872209 / 0.998833 | 2/64 |

**Encoder-decoder regression.** Both decoder gradients match XLA exactly. All four encoder gradients and `x.grad` fail. Crank's input gradient cosine against CPU is −0.036363. This is outside the accepted level 0 discrepancy (`42b91d40`, parameter cosine 0.999659). That earlier build differs, so the comparison alone cannot attribute the failure to a particular optimisation or fix.

Between decoder convolution backward and the last encoder ReLU, Crank uses `ttnn.scatter` with sum reduction along axis 1. The 32×256 FP32 output is block-sharded in L1 across eight 32×32 shards (dispatch `9273344`). Crank level 0 used interleaved DRAM, as did the flattened level 2 XLA scatter (`12076032`) and both level 2 ResNet-18 pool scatters. The original `scatter_device_operation.cpp` rejected sharded inputs but accepted this output. `writer_scatter.cpp` writes a logical row using a single base address plus byte offsets, which overlaps writes on split rows. The [Crank level 2 fixes](crank.md#level-2-scatter-and-compiler-queries) reproduced it in isolated upsampling and restored exact agreement with all eight XLA tensors. The original Tune result remains a regression.

## TT-XLA results

After [promotion](stack-alignment.md#layout-and-filter-promotion), the combined evidence covers **24/24 strict inference passes and 9/24 strict training passes**, with all eight original execution failures recovered including the extra 224×224 case. These results combine the original controls and targeted verification. The full matrix was not repeated.

| Remaining native training issues | Level 0 | Level 1 | Level 2 |
|---|---|---|---|
| [ResNet-18 64×64](#resnet-18-resolution-checks) · parameter cosine | 0.8114 | 0.8508 | 0.8538 |
| [AlexNet 224×224](#alexnet-training) · worst parameter cosine | 0.9150 | 0.9326 | 0.9531 |
| [Three small CNNs](#small-cnn-gradients) | Strict mismatch | Strict mismatch | Same tensors as level 1 |

Tiny MLP, Simple Transformer and ViT passed both modes at all three levels. Extra ResNet-18 level 1 training checks failed direction at 32×32 and 224×224. See [Crank](#tt-crank-results) for separate frontend gaps.

### Original matrix

Across **48 default-size checks**, 31 passed all CPU checks, 10 completed with numerical mismatches and seven failed to execute. No completed check reported a fallback. This table preserves the original results before the layout and filter candidates. Inference and training are separate captures. Each entry lists **levels 0 / 1 / 2**.

| Model · size | Inference | Native training |
|---|---|---|
| Tiny MLP · 128 | Pass / Pass / Pass | Pass / Pass / Pass |
| Tiny CNN · 8 | Pass / Pass / Pass | Mismatch / Mismatch / Readback failure |
| Residual CNN · 16 | Pass / Pass / Pass | Mismatch / Mismatch / Readback failure |
| Encoder-decoder · 32 | Pass / Pass / Pass | Mismatch / Mismatch / Readback failure |
| Simple Transformer · 64 | Pass / Pass / Pass | Pass / Pass / Pass |
| ViT · 32 | Pass / Pass / Pass | Pass / Pass / Pass |
| ResNet-18 · 64 | Pass / Pass / Pass | Direction failure at all levels |
| AlexNet · 224 | Pass / SIGFPE / SIGFPE | Direction failure / SIGFPE / SIGFPE |

Direction failures are strict mismatches that also failed the provisional gradient rating. The smaller CNNs retained good direction and magnitude. The [layout candidates](#layout-candidate-decisions) recovered five cases: two inference passes and three pre-existing training mismatches. With the two additional convolution fixes, both remaining AlexNet training runs and the extra 224×224 ResNet-18 run completed.

## TT-Crank results

See the [level 2 Tune results](#compiled-crank) and the separate [Tiny MLP checks](optimisations.md#native-crank-optimisation-levels). The [Crank checks](crank.md#compiled-operator-checks) subsequently recovered encoder-decoder inference and all seven previously blocked training paths. See the [training results](crank.md#native-training-integration) for strict checks and limitations. All eight [fixes](crank.md#candidate-decisions) are now standard. The following control predates their promotion.

Compiled level 0, `dd14b0d6` / suite `d317cfad`, build `f162827f0921`: **7/8 inference and 1/8 training checks passed**. All 16 recorded level 0. Each failure was a Crank `NotImplementedError`; no gradients were returned for those training runs. No completed check reported a fallback. Failed workers did not publish final fallback lists. These checks predate the layout and filter promotion. The failures occurred in the frontend before the affected backend paths.

| Model | Inference · output cosine | Native training · first blocker |
|---|---|---|
| Tiny MLP | Pass · 0.999999 | Pass · four parameters, cosine 0.9999995, norm ratio 1.000113 |
| Tiny CNN | Pass · 0.999999 | Forward passed; `aten.convolution_backward.default` |
| Residual CNN | Pass · 0.999997 | Forward passed; `aten.convolution_backward.default` |
| Encoder-decoder | `aten.index.Tensor` | Same failure in forward at `decoder.0` |
| Simple Transformer | Pass · 0.999993 | Forward passed; `aten.erf.default` in GELU backward |
| ViT | Pass · 0.999995 | Forward passed; `aten.erf.default` in GELU backward |
| ResNet-18 | Pass · 0.999961 | Forward compilation: `aten._native_batch_norm_legit_functional.default` |
| AlexNet | Pass · 0.999982 | Forward compilation: missing max-pool indices at `features.2` |

The saved `graphs/forward.py` and `graphs/backward.py` identify the ATen calls. The pinned [Crank lowerings](https://github.com/tenstorrent/tt-mlir/blob/7dfb85863cb481b0ff32476ad47ee984f671acff/tt-crank/python/tt_crank/torch/_compile.py) handle inference BatchNorm and ordinary convolution. Both 1×1 and 3×3 convolutions requested input and weight gradients. Both transformer backward graphs expand GELU into `erf` and other operations; XLA emits `ttnn.erf`. Nearest-neighbour upsampling uses indices on axes 2 and 3, outside Crank's supported multi-index pattern. XLA used gather in forward and scatter in backward.

Crank's compiled max-pool lowering returns `(result, None)`; training needs the second output. The [eager implementation](https://github.com/tenstorrent/tt-mlir/blob/7dfb85863cb481b0ff32476ad47ee984f671acff/tt-crank/src/torch/ops/elementwise.cpp#L211) creates zero placeholder indices on CPU. Eager execution was not tested as a workaround. Later failures may be hidden behind each first blocker.

All eight successful captures also passed `tt-profile compare` against level 0 XLA `c556bd88`. Tiny CNN, Residual CNN and ResNet-18 inference were identical. Tiny MLP input gradients and both bias gradients matched exactly; the weight gradients differed within tolerance. These are numerical comparisons only.

## Scope

The [campaigns](../benchmarks/README.md#campaigns) check the eight [benchmark models](../models/README.md#workloads) at their default sizes in evaluation mode and with native backward. Additional ResNet-18 checks cover 32, 64 and 224 pixels at TT-XLA level 1. Each capture uses seed 7, one cold BF16 step, no device timing or NoC, and the original strict CPU limits. Training uses fixed weights; these checks cannot establish convergence or performance.

TT-XLA uses the aligned stack, Performance executor, HiFi4 and FP32 accumulation. The original TT-Crank matrix uses compiled full graphs with level 0 explicitly passed to its backend. Crank does not accept the XLA precision overrides. Compare each frontend against eager CPU independently.

The [strict check and gradient rating](campaigns.md#numerical-checks) answer different questions. The strict check covers every returned tensor. Direction and magnitude use the concatenated parameter gradients, the worst individual parameter and a separate check of the input gradient. Missing gradients cannot qualify. A likely rounding discrepancy still counts as a strict failure.

## Reproduction

Campaign definitions and coverage tests: `f666810`. Standard builds: `134bcef`, clean snapshot `9f8ebd896239`, no optional patches. The TT-XLA campaign `a76102df` uses build `40f15703f4c6` and a shared queue of up to four workers. Level 0: `c556bd88`; level 1: `4288398c`; level 2 inference: `42f8f88b`; level 2 training: `c256a61c`; extra ResNet-18 sizes: `763f9c74`. The campaign resumed after a pause. AlexNet and ResNet-18 training run exclusively. Level 0 and 2 training for these two models completed as single-worker attempts `118cd5b6` and `8030b965`, respectively, on the same build. The two reused suites below each used one worker. Use the experiment store for campaigns and `4ebff851`, and the runs store for `702d8467` and `b66af114`.

## Sharded matmul verification

The [matched level 2 checks](optimisations.md#sharded-matmul-readers) cover both Transformer training cells. On `4ebff851` all 59 tensors passed against CPU, including six previously failing ViT gradients. Simple Transformer matched its control exactly. The guards reject unsafe layouts; direct callers must select legal alternatives.

All 38 TT-NN regressions passed, including nine previously failing cases and the 12 original multicast A cases. The standard TT-Metal tree `a363ddba4f99` and TT-MLIR tree `b7cf47dbe56d` match the combined experiment. [Decisions and limitations](optimisations.md#sharded-matmul-readers) distinguish the two operator-only checks from the ViT model path.

## Aligned TT-XLA execution failures

22 of 24 default-size inference checks passed with zero fallbacks. Every model passed at level 0. The minimum output cosine across the passing cells was 0.999961 (ResNet-18, level 0).

- **AlexNet inference and training, levels 1 and 2** (`4288398c`, `42f8f88b`, `8030b965`): SIGFPE during compilation. The classifier's three products have a single output row. Level 0 pads it to one full tile in interleaved DRAM. The aligned TT-NN `create_simple_matmul_program_config` clamps both per-core counts to the available tile counts and divides by them (`matmul_program_config.cpp` lines 1156–1161). The model traceback lacks the exact native instruction. Both direct [incomplete-tile controls](../patches/fixes/matmul-tiles/README.md) reproduced SIGFPE and passed with the guard.
- **Tiny CNN, Residual CNN and encoder-decoder training, level 2** (`c256a61c`): all forward outputs passed. The standard build returned no gradients. TTNN IR retains height sharding in L1 when converting tiled tensors to row-major for readback. Tiny CNN `%32` → `%33` uses a 32×8 shard; Residual CNN `%25` → `%26` and encoder-decoder `%88` → `%89` and `%115` → `%116` use 32×16 shards. The first two native backtraces identify `ttnn::to_layout`; all three fail the physical tile alignment assertion. Level 1 Tiny CNN uses interleaved DRAM. The aligned `TTNNDecomposeLayouts` checks padding when tilizing. The reference [readback guard](../patches/fixes/sharded-readback/README.md) also handles the reverse direction.
- **ResNet-18 224×224 training, level 1** (`763f9c74`): backward compilation failed after a passing forward output. TTIR `%867` computes `conv1.weight.grad` using a batch of three, a 112×112 filter, dilation two and 7×7 output. TTNN `%915` requires 103,040 circular-buffer pages against a 65,535-page limit. No gradients returned. This is a device buffer limit; host RSS was 4.00/30.26 GiB before the error.

## Small CNN gradients

All six level 0 and 1 training checks passed forward and provisional gradient quality with no fallbacks. Each failed strict CPU gradient checks. Model, fixture and CPU hashes matched across levels. Values below are parameter cosine / norm ratio, then the lowest individual parameter cosine.

| Model | Level 0 | Level 1 | Strict mismatches |
|---|---|---|---|
| Tiny CNN | 0.999480 / 0.998818, 0.998913 | 0.999480 / 0.998818, 0.998913 | First convolution weight and input |
| Residual CNN | 0.999860 / 0.999847, 0.999734 | 0.999979 / 1.000016, 0.999973 | First convolution weight |
| Encoder-decoder | 0.999659 / 0.999166, 0.998413 | 0.999659 / 0.999914, 0.998390 | Both encoder weights and biases, input; decoder weight at level 0 only |

`tt-profile compare` found identical Tiny CNN tensors. Moving from 0 to 1 resolved 478 Residual CNN weight elements and introduced three; encoder-decoder gained three failures in the second encoder weight and resolved one decoder weight element. Input gradient cosine stayed above 0.99882. Individual gradient norm ratios ranged from 0.98226 to 1.00072. The [earlier ReLU probes](optimisations.md#native-backward-diagnostics) support a rounding explanation for Tiny CNN and encoder-decoder. These captures lack probes, so precise attribution remains open.

## Layout candidate decisions

All five original failing cases completed on the [combined build](optimisations.md#aligned-layout-recovery). Neither guard changes arithmetic. Results are untimed and the original failures prevent valid before/after cycle comparisons.

| Tested selection | Evidence | Cost and limits | Decision |
|---|---|---|---|
| `aligned-matmul-tiles` | Incomplete M and N direct controls crashed; both now reject cleanly. Both AlexNet inference levels pass. | Host validation; Tiny MLP calls and memory unchanged. Invalid row-major inputs require a legal alternative. | **Promoted** for program selection. |
| `aligned-sharded-readback` | Three backward crashes resolved. All gradients and outputs exactly match level 1, including strict failures. Five compiler regressions pass. | One or two DRAM copies per affected model. Timing and incremental memory unknown. Only unaligned height-sharded host readback. | **Promoted** for readback. |

## ResNet-18 resolution checks

Inference passed at 32, 64 and 224 pixels at level 1 (cosines 0.999947, 0.999971 and 0.999990). At 64 pixels, levels 0 and 2 also passed.

| Level 1 training | Output cosine | Parameter cosine | Norm ratio | Opposite signs | Input cosine |
|---|---:|---:|---:|---:|---:|
| 32×32 `702d8467` | 0.821778 | 0.129481 | 0.986673 | 41.91% | 0.119112 |
| 64×64 `4288398c` | 0.998944 | 0.850769 | 0.994964 | 11.37% | 0.823741 |
| 224×224 `763f9c74` standard | 0.999907 | — | — | — | — |
| 224×224 `077d3928` four candidates | 0.999907 | 0.907404 | 0.994366 | 11.46% | 0.861704 |

At 64×64 the worst parameter was `layer1.1.bn2.bias.grad` (0.803604). 63/64 tensors failed strict checks at both smaller sizes. The largest input returned only the forward tensor on the standard build. It matched the recovered output exactly. On the combined build 61/64 tensors failed strict checks. The worst parameter was again `layer1.1.bn2.bias.grad` (0.830885). Parameter norm ratios ranged from 0.906 to 1.088. The first filter's weight cosine was 0.857125 versus 0.999923 with a fixed upstream gradient in isolation. The larger input still has a direction problem. The error is visible before backward reaches the first filter. Weight cosine falls from 0.999912 at `fc` to 0.960608 at `layer4.1.conv2`, 0.913989 at `layer3.1.conv2` and 0.867549 at `layer1.1.conv2`. There are no saved activation probes in this run to isolate individual gates.

| 64×64 training | Output cosine | Parameter cosine | Norm ratio | Opposite signs | Worst parameter cosine |
|---|---:|---:|---:|---:|---:|
| Level 0 `118cd5b6` | 0.998300 | 0.811392 | 1.034555 | 13.05% | 0.685709 |
| Level 1 `4288398c` | 0.998944 | 0.850769 | 0.994964 | 11.37% | 0.803604 |
| Level 2 `8030b965` | 0.999103 | 0.853838 | 0.989010 | 10.91% | 0.794766 |

All levels used the same fixture and eager reference. Earlier [ReLU probes](optimisations.md#native-backward-diagnostics) showed strong amplification at this size. These runs alone cannot distinguish BF16 sensitivity from another defect.

32×32 training `702d8467` used the preceding standard build. The three additional guards do not apply to its recorded linear or matmul operands. The [capture](optimisations.md#native-backward-diagnostics) recovered backward execution but failed direction checks. The output already differs in forward. Only `fc.bias.grad` passes, while the first convolution's weight gradient has cosine 0.15040 and the final projection's weight gradient has cosine 0.01589. Neither a matching overall norm nor completion without fallbacks establishes correctness.

The final residual block shows the largest local concern. `layer4.1.bn2` bias and weight gradient cosines are 0.8246 and 0.6166; `layer4.1.conv2` weight cosine is 0.0073 with a 3.27× norm. The backward FX graph records `getitem_96` and `getitem_97` as FP32. TTNN IR `%55`–`%57` squares the saved inverse standard deviation in BF16 before widening. This pattern occurs at all 20 BatchNorm layers. Five reduce only two values per channel. The [isolated check](optimisations.md#aligned-singleton-batchnorm) retained high cosine. Accumulated rounding and changed ReLU masks are plausible; the full capture has no intermediate probes to establish causation.

## AlexNet training

Level 0 completed, but 15 of 18 tensors failed strict checks. Parameter cosine / norm ratio was 0.993491 / 1.003714; `features.0.weight.grad` was 0.914961 / 1.011508 and `x.grad` cosine was 0.913867. The output classifier's weight and bias passed. Both hidden classifier layers already showed gradient errors before reaching the first convolution in backward.

The level 0 first filter consumed row-major input. The isolated **level 1** filter instead consumed tiled input and showed a severe packing discrepancy (`6a41524d`). That isolated defect cannot explain all level 0 discrepancies.

| Four candidates `077d3928` | Output cosine | Parameter cosine / norm ratio | Worst parameter cosine | Input cosine | Rating |
|---|---:|---:|---:|---:|---|
| Level 0 | 0.999982 | 0.993491 / 1.003714 | 0.914961 | 0.913867 | Fail |
| Level 1 | 0.999986 | 0.995401 / 0.997824 | 0.932573 | 0.932158 | Fail |
| Level 2 | 0.999992 | 0.997285 / 0.999707 | 0.953112 | 0.952278 | Warning |

At level 0 all 18 tensors were identical to `118cd5b6`. At every level only the output and final classifier gradients passed strict checks. `classifier.3` weight-gradient relative L2 reached 9.20%, 6.28% and 6.90% in level order. `features.0.weight.grad` was the worst parameter by cosine at all levels. Parameter norm ratios across levels ranged from 0.941 to 1.043. An upstream activation or routing discrepancy is plausible, but its source remains unconfirmed.

## Input convolution checks

[Two isolated layers](optimisations.md#aligned-input-filters) reproduced the 224×224 problems without downstream activation changes. One cold level 1 step, standard `6a41524d` → all four candidates `f9246e30`:

| First filter | Weight cosine | Weight norm ratio | Relative L2 | Strict result |
|---|---:|---:|---:|---|
| AlexNet | 0.032223 → 0.999961 | 0.493180 → 1.000063 | 110.07% → 0.885% | Weight mismatch; all other tensors pass |
| ResNet-18 | Missing → 0.999923 | Missing → 0.999739 | Missing → 1.244% | Weight mismatch; output and input gradient pass |

The unpatched AlexNet level 0 row-major control `c5e1078f` reproduced the combined build's three gradients exactly. All 723 strict weight errors were identical. Five were newly visible and five worsened compared with the mispacked tiled control. The one-hot test separately confirmed that the correct filter taps are now read. Both strict failures stay excluded from performance rankings.

Packing alone (`4237fe1d`) produced all four AlexNet tensors exactly as the combined build did, without changing compiler IR or dispatch count from the failed level 1 comparison. This isolates the recovery to filter packing. The split build issued 28 more calls at the same tracked peak.

The unpatched ResNet-18 level 0 filter `9ccba720` ran without the split. Both gradients were identical to the recovered layer, including all 700 failing weight elements. For each network the independent row-major path and corrected path agree on every gradient. The **pre-existing mismatch** classification applies to the isolated layers. Attribution of remaining whole-model discrepancies is inconclusive where no standard gradient was returned.

## Convolution candidate decisions

| Tested selection | Evidence | Cost and limits | Decision |
|---|---|---|---|
| `aligned-sliced-packing` | One-hot errors 6,493 → 0. Packing alone restored AlexNet filter weight cosine 0.032223 → 0.999961. | 49 calls unchanged, 217,776 fewer tracked peak bytes. Five new and five worsened errors versus mispacked data; none versus the working row-major control. | **Promoted** for multi-slice weight packing. |
| `aligned-conv-halo` | 103,040-page failure resolved, both FileCheck modes pass, ResNet-18 gradients match independent layer control. | 59 ResNet-18 layer calls, 80,396,248 peak bytes. Split also triggered on AlexNet where native slicing sufficed. Cycles unknown. | **Promoted with packing** for capacity. |

All four fixes are standard on aligned TT-XLA and TT-Crank. The [whole-model checks](optimisations.md#aligned-input-filters) establish that execution recovers. They do not establish training convergence, strict agreement for the full networks or a speedup.

## Resource checks

`tt-profile compilation` reports no host RAM reservation overruns or missing peaks among the 49 standard XLA campaign captures. The largest recorded peak was 10.00/30.61 GiB for 64×64 level 2 ResNet-18 training. Failed runs have partial peaks. The larger-input training path was incomplete, so these measurements do not support reducing reservations. All 16 Crank peaks were recorded within their reservations. The maximum was 1.12/9 GiB for AlexNet inference. Failed Crank training checks stopped before gradients; their partial peaks cannot predict the memory needed to complete training.
