# Model correctness · Blackhole TT-Sim

This report preserves strict results. See [known issues](known_issues.md) for accepted and deferred findings and [notes](../notes.md) for active work.

## Aligned baseline · 39fc875

Campaigns `3dfeeecc` (XLA Performance) and `ccebdb61` (compiled Crank) ran all eight default-size models at levels 0–2. Each used one cold BF16 step, seed 7, standard fixes and no timing. All 96 executed without CPU fallbacks. All 48 inference checks passed. In each of the six training suites, Tiny MLP, Simple Transformer and ViT passed strict CPU checks. The three small CNNs, AlexNet and ResNet-18 had strict mismatches. See the separate [timed baseline](optimisations.md#aligned-performance-baseline).

| Frontend | L0 suite | L1 suite | L2 suite |
|---|---|---|---|
| XLA | `7632562a` | `f4642c5d` | `14de9d61` |
| Crank | `d1c67748` | `b5d7fd92` | `baaf0de2` |

## Interpreting BF16 agreement

Magnitude alone can hide a large change in the update. For gradient norm ratio `r` and cosine `c`, relative L2 is `sqrt(1 + r² − 2rc)`. At equal norms, cosine 0.9995 gives about 3% relative error; 0.81 gives about 62%. [ResNet-18](#resnet-18-resolution-checks) reaches the latter range at 64×64. [AlexNet](#alexnet-training) has a high overall cosine but weaker first-layer gradients. BF16 rounding can change activation masks and amplify small errors. A single backward step cannot establish that those changes are harmless during training.

[Strict checks](campaigns.md#numerical-checks) cover each output and gradient. The gradient rating summarises direction and magnitude separately. Fixed weights and a single backward pass cannot establish convergence. The following controls predate the aligned baseline; their failures describe specific revisions.

## Tune level 2 training verification

[Tune](../benchmarks/presets/tune.json), `f80ce36`, snapshot `092f3189d5a7`, one cold native training step at BF16, HiFi4/FP32, seed 7, one worker. No timing or fallbacks. Strict counts include output, input gradient and parameter gradients. Both frontends passed all forward outputs.

### Aligned XLA

Performance `f325d96a` matched all 141 tensors from `1e399f76`, `4ebff851` and `8030b965`. All 159 applicable calls used the requested precision.

### Compiled Crank

`f85c4f53` predates [scatter and mock mesh fixes](crank.md#level-2-scatter-and-compiler-queries). Eight mesh 9 convolution records disagree with mesh 1 and TTNN IR on FP32. Missing lifecycle markers prevent reliable dispatch counts or precision attribution.

| Workload | Strict XLA / Crank | XLA cosine / norm ratio | Crank cosine / norm ratio | Weakest cosine XLA / Crank |
|---|---|---|---|---|
| Tiny MLP 128 | 6/6 · 6/6 | 0.999999 / 1.000008 | 0.999999 / 1.000113 | 0.999999 / 0.999999 |
| Residual CNN 16×16 | 3/4 · 3/4 | 0.999979 / 1.000016 | 0.999979 / 1.000016 | 0.999973 / 0.999973 |
| Simple Transformer 32×64 | 20/20 · 20/20 | 0.999965 / 0.998683 | 0.999984 / 0.998951 | 0.999756 / 0.999944 |
| Encoder-decoder 32×32 | 3/8 · 3/8 | 0.999659 / 0.999914 | 0.465792 / 0.868625 | 0.998390 / −0.128298 |
| ViT 32×32 | 39/39 · 39/39 | 0.999982 / 0.996650 | 0.999989 / 0.999081 | 0.999551 / 0.999551 |
| ResNet-18 64×64 | 1/64 · 2/64 | 0.853838 / 0.989010 | 0.869345 / 0.987856 | 0.794766 / 0.773173 |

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

**Encoder-decoder regression.** Both decoder gradients matched XLA, but four encoder gradients and `x.grad` failed. CPU input-gradient cosine was −0.036363. Crank scatter `9273344` split logical rows across eight shards; XLA `12076032` used interleaved DRAM. The [full-row guard](crank.md#level-2-scatter-and-compiler-queries) restored exact agreement with all eight XLA tensors. The table preserves the failed control.

## TT-XLA results

### Original matrix

Aligned Performance control `a76102df`, standard build `40f15703f4c6` (`134bcef`, snapshot `9f8ebd896239`), seed 7, one cold BF16 step, HiFi4/FP32, no timing. Levels 0 / 1 / 2 per cell. Of 48 checks, 31 passed, ten had numerical mismatches and seven failed to execute. Direction failures also failed the gradient rating.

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

The [layout checks](operator-results.md#aligned-layout-recovery) recovered five executions. [Filter checks](operator-results.md#aligned-input-filters) recovered both remaining AlexNet training runs and the extra ResNet-18 224×224 case. [Sharded matmul guards](operator-results.md#sharded-matmul-readers) restored all six ViT gradients in `4ebff851`. The matrix includes those passing Transformer checks.

## Aligned TT-XLA execution failures

- **AlexNet inference and training, levels 1 and 2** (`4288398c`, `42f8f88b`, `8030b965`): SIGFPE during compilation. The classifier's three products have a single output row. Level 0 pads it to one full tile in interleaved DRAM. The aligned TT-NN `create_simple_matmul_program_config` clamps both per-core counts to the available tile counts and divides by them (`matmul_program_config.cpp` lines 1156–1161). The model traceback lacks the exact native instruction. Both direct [incomplete-tile controls](../patches/fixes/matmul-tiles/README.md) reproduced SIGFPE and passed with the guard.
- **Tiny CNN, Residual CNN and encoder-decoder training, level 2** (`c256a61c`): all forward outputs passed. The standard build returned no gradients. TTNN IR retains height sharding in L1 when converting tiled tensors to row-major for readback. Tiny CNN `%32` → `%33` uses a 32×8 shard; Residual CNN `%25` → `%26` and encoder-decoder `%88` → `%89` and `%115` → `%116` use 32×16 shards. The first two native backtraces identify `ttnn::to_layout`; all three fail the physical tile alignment assertion. Level 1 Tiny CNN uses interleaved DRAM. The aligned `TTNNDecomposeLayouts` checks padding when tilizing. The reference [readback guard](../patches/fixes/sharded-readback/README.md) also handles the reverse direction.
- **ResNet-18 224×224 training, level 1** (`763f9c74`): backward compilation failed after a passing forward output. TTIR `%867` computes `conv1.weight.grad` using a batch of three, a 112×112 filter, dilation two and 7×7 output. TTNN `%915` requires 103,040 circular-buffer pages against a 65,535-page limit. No gradients returned. This is a device buffer limit; host RSS was 4.00/30.26 GiB before the error.

## TT-Crank results

Compiled level 0, `dd14b0d6` / `d317cfad`, build `f162827f0921`. All eight successful captures passed against XLA `c556bd88`. The other eight stopped at frontend `NotImplementedError` before gradients. Failed workers lack final fallback lists. [Operator checks](crank.md#compiled-operator-checks) and [native training](crank.md#native-training-integration) document recovery.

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

## Small CNN gradients

All six level 0 and 1 training checks passed forward and provisional gradient quality with no fallbacks. Each failed strict CPU gradient checks. Model, fixture and CPU hashes matched across levels. Values below are parameter cosine / norm ratio, then the lowest individual parameter cosine.

| Model | Level 0 | Level 1 | Strict mismatches |
|---|---|---|---|
| Tiny CNN | 0.999480 / 0.998818, 0.998913 | 0.999480 / 0.998818, 0.998913 | First convolution weight and input |
| Residual CNN | 0.999860 / 0.999847, 0.999734 | 0.999979 / 1.000016, 0.999973 | First convolution weight |
| Encoder-decoder | 0.999659 / 0.999166, 0.998413 | 0.999659 / 0.999914, 0.998390 | Both encoder weights and biases, input; decoder weight at level 0 only |

`tt-profile compare` found identical Tiny CNN tensors. Moving from 0 to 1 resolved 478 Residual CNN weight elements and introduced three; encoder-decoder gained three failures in the second encoder weight and resolved one decoder weight element. Input gradient cosine stayed above 0.99882. Individual gradient norm ratios ranged from 0.98226 to 1.00072. The [earlier ReLU probes](operator-results.md#native-backward-diagnostics) support a rounding explanation for Tiny CNN and encoder-decoder. These captures lack probes, so precise attribution remains open.

## ResNet-18 resolution checks

Inference passed at 32, 64 and 224 pixels at level 1 (cosines 0.999947, 0.999971 and 0.999990). At 64 pixels, levels 0 and 2 also passed.

| Level 1 training | Output cosine | Parameter cosine | Norm ratio | Opposite signs | Input cosine |
|---|---:|---:|---:|---:|---:|
| 32×32 `702d8467` | 0.821778 | 0.129481 | 0.986673 | 41.91% | 0.119112 |
| 64×64 `4288398c` | 0.998944 | 0.850769 | 0.994964 | 11.37% | 0.823741 |
| 224×224 `763f9c74` standard | 0.999907 | — | — | — | — |
| 224×224 `077d3928` four candidates | 0.999907 | 0.907404 | 0.994366 | 11.46% | 0.861704 |

At 32×32 and 64×64, 63/64 tensors failed strict checks. At 224×224 the recovered output matched standard exactly; 61/64 tensors failed. Weight cosine fell from 0.999912 at `fc` to 0.960608 at `layer4.1.conv2` and 0.857125 at the first filter. That filter reached 0.999923 with a fixed upstream gradient in isolation. The 224×224 capture lacks probes to attribute the divergence to individual gates.

| 64×64 training | Output cosine | Parameter cosine | Norm ratio | Opposite signs | Worst parameter cosine |
|---|---:|---:|---:|---:|---:|
| Level 0 `118cd5b6` | 0.998300 | 0.811392 | 1.034555 | 13.05% | 0.685709 |
| Level 1 `4288398c` | 0.998944 | 0.850769 | 0.994964 | 11.37% | 0.803604 |
| Level 2 `8030b965` | 0.999103 | 0.853838 | 0.989010 | 10.91% | 0.794766 |

All levels used the same fixture and eager reference. Earlier [ReLU probes](operator-results.md#native-backward-diagnostics) showed strong amplification at this size. These runs alone cannot distinguish BF16 sensitivity from another defect.

At **32×32** (`702d8467`, preceding standard build), `layer4.1.conv2` weight cosine is 0.0073 with a 3.27× norm. FX records `getitem_96` and `getitem_97` as FP32. TTNN IR `%55`–`%57` squares the saved inverse standard deviation in BF16 before widening. All 20 BatchNorm layers follow this pattern; five reduce only two values per channel. The [isolated check](operator-results.md#aligned-singleton-batchnorm) retained high cosine. The full capture lacks intermediate probes to establish causation.

## AlexNet training

At level 0 the first filter consumed row-major input. The level 1 tiled packing defect therefore cannot explain the level 0 mismatch. The four-fix build used the same fixture.

| Four candidates `077d3928` | Output cosine | Parameter cosine / norm ratio | Worst parameter cosine | Input cosine | Rating |
|---|---:|---:|---:|---:|---|
| Level 0 | 0.999982 | 0.993491 / 1.003714 | 0.914961 | 0.913867 | Fail |
| Level 1 | 0.999986 | 0.995401 / 0.997824 | 0.932573 | 0.932158 | Fail |
| Level 2 | 0.999992 | 0.997285 / 0.999707 | 0.953112 | 0.952278 | Warning |

At level 0 all 18 tensors were identical to `118cd5b6`. At every level only the output and final classifier gradients passed strict checks. `classifier.3` weight-gradient relative L2 reached 9.20%, 6.28% and 6.90% in level order. `features.0.weight.grad` was the worst parameter by cosine at all levels. Parameter norm ratios across levels ranged from 0.941 to 1.043. An upstream activation or routing discrepancy is plausible, but its source remains unconfirmed.

## Input convolution checks

[Two isolated layers](operator-results.md#aligned-input-filters) reproduced the 224×224 problems without downstream activation changes. One cold level 1 step, standard `6a41524d` → all four candidates `f9246e30`:

| First filter | Weight cosine | Weight norm ratio | Relative L2 | Strict result |
|---|---:|---:|---:|---|
| AlexNet | 0.032223 → 0.999961 | 0.493180 → 1.000063 | 110.07% → 0.885% | Weight mismatch; all other tensors pass |
| ResNet-18 | Missing → 0.999923 | Missing → 0.999739 | Missing → 1.244% | Weight mismatch; output and input gradient pass |

The unpatched AlexNet level 0 row-major control `c5e1078f` reproduced the combined build's three gradients exactly. All 723 strict weight errors were identical. Five were newly visible and five worsened compared with the mispacked tiled control. The one-hot test separately confirmed that the correct filter taps are now read. Both strict failures stay excluded from performance rankings.

Packing alone (`4237fe1d`) produced all four AlexNet tensors exactly as the combined build did, without changing compiler IR or dispatch count from the failed level 1 comparison. This isolates the recovery to filter packing. The split build issued 28 more calls at the same tracked peak.

The unpatched ResNet-18 level 0 filter `9ccba720` ran without the split. Both gradients were identical to the recovered layer, including all 700 failing weight elements. For each network the independent row-major path and corrected path agree on every gradient. The **pre-existing mismatch** classification applies to the isolated layers. Attribution of remaining whole-model discrepancies is inconclusive where no standard gradient was returned.

The [packing fix](../patches/fixes/conv-sliced-weight-packing/README.md) corrected all 6,493 one-hot errors. The [halo guard](../patches/fixes/conv-halo-capacity/README.md) avoided the 103,040-page failure. [Combined costs](operator-results.md#aligned-input-filters) include both changes. Neither failed control supports a speed comparison.

## Original control resources

All 49 XLA and 16 Crank peaks were recorded within reservations. Maxima were 10.00/30.61 GiB (XLA ResNet-18 L2 training) and 1.12/9 GiB (Crank AlexNet inference). Failed attempts have partial peaks; these results cannot justify lower reservations.
