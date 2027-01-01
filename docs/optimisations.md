# Optimisation overview

Use level 1 as the shared inference starting point. Check the emitted TTNN IR and dispatch attributes: an enabled pass can leave the graph unchanged. [Aligned](stack-alignment.md#configurations) results below measure cold steps. The [reference](../revisions.lock) experiments use different pins and instrumentation. Compare only within matched groups on Blackhole TT-Sim.

| Engineering question | Evidence |
|---|---|
| Which options affect lowering? | [TT-XLA settings](#compiler-settings), [Crank levels](#native-crank-optimisation-levels), [Workbench overrides](#workbench-overrides) |
| Which settings reduced device cycles? | [Aligned baseline](#aligned-performance-baseline), [reference inference](#full-tt-xla-inference-baseline), [Focus fusion and layout](focus-results.md), [ResNet-18 folding](#measured-resnet-18-inference) |
| Which paths are safe? | [Model correctness](model-correctness.md), [operator evidence](operator-results.md), [guard costs](roadmaps/kernel_improvements.md) |
| What remains experimental? | [Performance sets](#tt-xla-performance-experiments), [Crank inference](#crank-inference-candidates), [kernel replacements](#native-kernel-candidates) |

## Compiler settings

Workbench verifies requested settings against the TT-XLA backend and PJRT plugin. Check emitted IR and device dispatches: graph shape, tile alignment and sharding determine which transformations take effect.

| Native capability | Defaults and constraints on the pinned stack |
|---|---|
| Optimisation level | Level 0 still permits pattern fusion. Level 1 adds convolution weight preparation; level 2 adds memory layout analysis. |
| Execution | [Benchmark tiers](../benchmarks/README.md#benchmark-tiers) use the ordinary executor by default. Custom profiles and suites default to the metadata interpreter for source attribution through StableHLO, TTIR, TT-NN and Tracy. Fusion can lose markers. See [training results](focus-results.md#focus-executor-confirmation). |
| Autograd | AOTAutograd defaults on. Disabling it requires inference. Lazy execution defaults off and requires metadata-mode inference. |
| Frontend fusion | FX fusion, composite handling and transpose/matmul fusion default on. `--conv-multiply-fusion` enables inference BatchNorm decomposition and channel-scale folding; it defaults off. |
| Constant evaluation | Constant subgraphs run on CPU by default. Moving constant inputs to system memory requires constant evaluation. |
| D2M | Generates kernels for eligible elementwise chains at levels 1 and 2. Off by default; see [simulator failures](#standard-build-confirmation). |
| Memory and weights | Experimental TT-NN DRAM saving can add transfers. Block-float weight conversion requires BF16 inference and eligible matrix or linear tiles. |

Level 0 requests HiFi4 and FP32 accumulation. Levels 1 and 2 can defer to individual operations. Match both explicitly. LoFi through HiFi4 use one to four matrix multiply phases. FP32 destination registers still allow kernel-dependent reloads and rounding: the [Blackhole matrix engine](https://github.com/tenstorrent/tt-metal/blob/d04395ed862b4c65eb6877000c40200f456cb74e/docs/source/tt-metalium/tt_metal/advanced_topics/fp32_accuracy.rst) aligns products in groups of eight.

### Workbench overrides

- `--maximum-performance` selects level 2, HiFi4, FP32 accumulation, FX fusion, composites, CPU constant evaluation, transpose/matmul, Conv + scale and D2M fusion. Explicit options override the preset.
- `--nhwc-input` packs images on CPU for inference and restores logical NCHW inside the graph. Host packing time is separate from device span.
- [Compiler controls](../patches/performance/compiler-controls/README.md) expose binary activation fusion at all levels and layout diagnostics at levels 1 and 2. At level 2, layout search defaults to 64 legal layouts and a 95% tensor L1 cap. Full inner dimension requires block shards. Activation reuse requires height shards and a split reader, and disables double buffering.
- [phase4-controls](../patches/performance/phase4-controls/README.md) extends level 2 with combined full-inner and double buffering, block heights, width divisors, height-shard reader splitting, halo reallocation and layout beam width (default 8). `auto-grid` ranks layouts by estimated tile work and reshard cost. It requires BF16 and explicit HiFi4. Verify actual blocks and grids.

## Native compiler optimisations

On the [aligned stack](stack-alignment.md), TT-MLIR `7dfb8586` configures matmul programs automatically when memory layout analysis is off. DRAM-sharded matmul is optional at level 2. Dispatches and speedups remain unverified.

### Native Crank optimisation levels

The [pinned Crank backend](https://github.com/tenstorrent/tt-mlir/blob/7dfb85863cb481b0ff32476ad47ee984f671acff/tt-crank/src/engine/compile.cpp) passes `CompileOption.OPT_LEVEL` into TT-MLIR and hashes the resolved pipeline options into the compilation key. The aligned Crank build has `TTMLIR_ENABLE_OPMODEL=ON` and `TTMLIR_DISABLE_MOCK_DEVICE=OFF`. [TT-MLIR](https://github.com/tenstorrent/tt-mlir/blob/7dfb85863cb481b0ff32476ad47ee984f671acff/include/ttmlir/Dialect/TTNN/Pipelines/TTNNPipelines.h) enables the optimiser and convolution/multiply fusion at levels 1 and 2. Level 2 adds memory layout analysis. Above level 0, unset math fidelity and FP32 accumulation defer to TT-NN. Crank exposes `MATH_FIDELITY` and `FP32_DEST_ACC_EN` for explicit overrides.

Compiled and regional Crank default to level 0. Both require the [Blackhole descriptor override](setup.md#compatibility) at all levels. The [worker](../scripts/crank.sh) preserves slow dispatch and grid validation; unknown descriptor hashes or higher-priority overrides block execution.

Compiled Tiny MLP training (`9fee05ce`, [preset](../benchmarks/presets/crank-levels.json), `e65ae2593663`, 1×128, one cold BF16 step, seed 7) passed 6/6 tensors at each level. Both higher levels matched level 0 exactly. Parameter cosine against CPU was 0.99999947 (minimum 0.99999940). Historical call counts include compiler queries; see [mock attribution](crank.md#level-2-scatter-and-compiler-queries).

## Aligned performance baseline

Blackhole TT-Sim, `39fc875`, standard fixes, seed 7, BF16. XLA Performance used four workers, HiFi4 and FP32 accumulation. Compiled Crank used one worker and native precision settings (explicit HiFi4/FP32 at L1–L2). Each cell is one cold device span in cycles, without NoC. Training includes forward and native backward. Compare levels within each frontend; worker counts differ across frontends. No repeat variability was measured.

All 84 timings were complete, with no fallbacks or RAM reservation overruns. All inference checks passed. Asterisks mark training mismatches excluded from rankings. ResNet-18 appears only in the [correctness baseline](model-correctness.md#aligned-baseline--39fc875).

| Inference | XLA L0 | XLA L1 | XLA L2 | Crank L0 | Crank L1 | Crank L2 |
|---|---:|---:|---:|---:|---:|---:|
| Suite | `25bb93fc` | `21feb26a` | `330b1845` | `6ee5bdd2` | `7558d7e0` | `66a34913` |
| Tiny MLP 128 | 16,851 | 16,851 | 19,810 | 37,072 | 37,072 | 40,107 |
| Tiny CNN 8² | 31,740 | 22,549 | 23,653 | 31,740 | 22,901 | 23,959 |
| Residual CNN 16² | 55,206 | 35,296 | 34,189 | 55,206 | 35,645 | 34,500 |
| Encoder-decoder CNN 32² | 70,740 | 37,977 | 40,854 | 884,954 | 852,474 | 850,489 |
| Simple Transformer 64 | 120,773 | 112,686 | 119,907 | 120,533 | 112,650 | 120,263 |
| ViT 32² | 268,755 | 252,589 | 258,741 | 274,047 | 257,865 | 264,961 |
| AlexNet 224² | 314,826 | 351,298 | 429,669 | 409,342 | 476,414 | 554,760 |

| Training | XLA L0 | XLA L1 | XLA L2 | Crank L0 | Crank L1 | Crank L2 |
|---|---:|---:|---:|---:|---:|---:|
| Suite | `2c3f74ba` | `d1eab84a` | `05987dae` | `39bfb858` | `9883a1bd` | `7d01362f` |
| Tiny MLP 128 | 88,574 | 88,574 | 105,528 | 69,506 | 69,506 | 83,159 |
| Tiny CNN 8²* | 712,769 | 185,832 | 199,169 | 704,157 | 177,268 | 188,635 |
| Residual CNN 16²* | 503,436 | 228,386 | 232,875 | 635,660 | 360,989 | 373,845 |
| Encoder-decoder CNN 32²* | 4,515,478 | 3,533,748 | 3,590,401 | 2,457,524 | 1,450,400 | 1,490,506 |
| Simple Transformer 64 | 695,330 | 663,322 | 757,817 | 482,024 | 458,263 | 540,178 |
| ViT 32² | 1,409,484 | 1,344,626 | 1,526,725 | 987,592 | 938,883 | 1,097,638 |
| AlexNet 224²* | 18,034,597 | 16,916,599 | 17,135,419 | 21,558,195 | 20,532,847 | 21,211,202 |

L1 used fewer cycles than L2 on every training workload on both frontends. For inference, L2 improved over L1 on both Residual CNN runs and marginally on Crank Encoder-decoder CNN. AlexNet inference regressed at both higher levels.

## Workbench optimisations

### TT-XLA performance experiments

See [active performance sets](../patches/performance/README.md) and the [retired experiment log](../patches/archive/README.md) for implementation details, replacements and reasons for retirement.

| Control or experiment | Measured effect or limitation |
|---|---|
| `compiler-controls` | At 64×64 (`f7211dfa`), TT-NN double buffering saved 34.2% vs native folding, TT-MLIR binary activation fusion 2.9%, both together 36.8% (`2a061289`). Buffers consume additional L1. Native folding and these controls supersede the standalone P2/P3 experiments. |
| P1 NHWC | [Combined L2 inference](#full-tt-xla-inference-baseline) reduced ResNet-18 permutations. Host input packing is separate. |
| P4 L1 residency | 64×64 inference unchanged at 378,086 cycles. |
| [P5 compact gradients](../patches/archive/performance/p5-compact-gradients/README.md) | 64×64 native BF16 training failed strict checks on both builds (cosine 0.878, norm ratio 1.015, zero fallbacks). Missing backward timings: control 2, P5 69. Retired as inconclusive. |
| P6 split-K | 32×32 inference passed but took 1.4% more cycles than control. |
| Activation reuse | 224×224 inference passed but selected block shards, leaving reuse off. Span rose 19.6% vs native folding. |
| `phase4-controls` | Convolution, grid, beam and halo overrides are implemented. Their performance and the effect of host NHWC packing are unverified. |

### Fusion and layout

On reference TT-XLA, level 1 reduced the sum of Focus medians by 29.2% in inference and 41.5% in training versus level 0. At matched HiFi4/FP32, combined GELU and attention fusion reduced Transformer inference cycles by 33.1% versus level 1. Training retains extra consumers for backward. Binary activation fusion separately failed a Transformer gradient. See [matched results and IR](focus-results.md#shared-tt-xla-verification).

## Crank inference candidates

The [three untested candidates](../patches/candidates/README.md#crank-performance-candidates) target spatial indexing, parameter tiling and pooled feature layout. The standard L1 inference traces `7558d7e0` (Crank) and `21feb26a` (XLA) used one cold BF16 step with device timing only. Both passed all seven models without fallbacks. Worker counts differed (one vs four); the traces identify costs and lowering differences, not measured candidate gains.

## Native kernel candidates

The [four opt-in replacements](../patches/candidates/README.md#native-replacements) use existing TT-NN shard-aware writes, strided matmul readers, automatic convolution slicing and direct unpadded readback. Workbench changes the writer, program selection or compiler lowering for each case. The optional [segmented halo extension](../patches/candidates/aligned-segmented-halo/README.md) also changes TT-NN weight planning and DRAM slice scheduling. Crank scatter has offline checks only. [Existing costs](roadmaps/kernel_improvements.md) describe the working controls.

Aligned XLA `4cab2ffe` (snapshot `f5da59d3928a`, series `73a52998e153`, build `6dd37c2d4c88`) combined `aligned-native-matmul`, `aligned-native-halo`, `aligned-segmented-halo` and `aligned-native-readback` in that order. [MLP training](../benchmarks/presets/transformer-mlp.json) used Performance level 2, one worker, one cold BF16 step, HiFi4/FP32 and seed 7. Both layers passed 6/6 tensors with zero fallbacks. IR and dispatches confirm `transpose_a` on sharded inputs. No timing or NoC.

| MLP input | Strict CPU | Parameter gradient cosine / norm ratio | Backward transposed A | Calls | Peak live bytes | Peak host RSS / reservation |
|---|---|---|---|---:|---:|---|
| Transformer 1×32×64 | Pass | 0.999992 / 1.000406 | Block-sharded L1, 2D multicast on both weight gradients | 53 | 212,992 | 0.78 / 5 GiB |
| ViT 1×64×64 | Pass | 0.999993 / 1.000299 | Block-sharded L1, 2D multicast on both weight gradients | 53 | 323,584 | 0.79 / 5 GiB |

[Standalone checks](../patches/README.md#standalone-regressions) on the same build passed both halo fallbacks, segmented geometry and readback FileCheck (`ee5cbc2bd917`). All 38 BF16 matmul cases matched CPU exactly (`6bafc7e5dc86`), including reuse readers absent from the MLP traces. The [halo compiler checks](../patches/candidates/aligned-native-halo/README.md#validation-and-limitations) exposed separate build and dialect dependencies.

**Three-model verification.** `03019505` reused `0404204e` (snapshot `ac0695dd84e3`, series `99adc9903b20`, build `26b498b77765`) with the operation model compiled into TTIR decomposition. All 63 tensors matched [standard level 2](model-correctness.md#aligned-baseline--39fc875) `14de9d61` exactly. The untimed suites used the same models, backend pins, image, fixtures, references and numerical settings. Workbench changed from `39fc875` to `ff34229` plus the candidate edit; worker caps were four and three.

**Matched timing.** Workbench `fe95cad`, snapshot `4ae4d843f156`, standard fixes `3c9c11aa5bc3` → all four candidates `a850623e495a` (series `59e45cead998`). One cold native BF16 training step on Blackhole TT-Sim, Performance executor, seed 7, HiFi4/FP32, no NoC. Build-specific kernel caches had different hit rates; host time includes compilation. Device span includes gaps. These are combined effects with no repeat estimate.

Level 2 `2782f190` → `292f1fbc`, three workers each. Standard spans reproduced `05987dae`. All 63 tensors matched exactly, with complete timing, no CPU fallbacks, unchanged tracked peak live memory and requested precision on all 83 applicable calls. The two attention models spent more cycles in matmul and fewer in dispatch gaps. Tiny CNN remains unranked.

| Model | Strict CPU | Parameter cosine / norm ratio | Calls | Device span (cycles) | Peak host RSS / reserved GiB, timed pair |
|---|---|---|---:|---:|---:|
| Tiny CNN 8×8 | 2/4 · pre-existing mismatch | 0.999480 / 0.998818 | 59 → 58 | 199,169 → 199,146 | 0.91 / 5 |
| Simple Transformer 32×64 | 20/20 · pass | 0.999965 / 0.998683 | 365 → 364 | 757,817 → 756,832 (−0.13%) | 1.51 / 4 |
| ViT 32×32 | 39/39 · pass | 0.999982 / 0.996650 | 698 → 691 | 1,526,725 → 1,517,874 (−0.58%) | 1.77 / 4 |

The [level 1 input filters](../patches/candidates/aligned-native-halo/README.md#performance) reproduced the combined result with native halo alone. All seven tensors matched the standard build, retaining two strict weight-gradient mismatches. AlexNet's isolated filter used ordinary batched height slicing (7,123,251 → 2,543,574 cycles). ResNet-18 retained the split (21,910,512 cycles on all three builds). Both are unranked diagnostics.

| Candidate | Correctness and coverage | Performance and memory | Decision |
|---|---|---|---|
| [Matmul](../patches/candidates/aligned-native-matmul/README.md#performance) | Both MLPs, four reader suites and both attention models pass | Small span reductions; remote reads and staging unknown | Retain guards pending cache rebinding and repeatability checks. |
| [Native halo](../patches/candidates/aligned-native-halo/README.md#level-0-grid-validation) | `945ddb16` passes compiler checks; corrected mock grid restores all AlexNet filter gradients at level 0 | AlexNet filter used 12 fewer calls at level 0 and 28 fewer at level 1; unchanged tracked peaks | Consider for aligned TT-XLA with the split fallback retained. |
| [Segmented halo](../patches/candidates/aligned-segmented-halo/README.md#validation-and-limitations) | Geometry passes; neither filter dispatched segments | Repeated gathers and writes may add work | Keep opt-in until a device reproducer exercises it. |
| [Readback](../patches/candidates/aligned-native-readback/README.md#performance) | Padded width 8 matches standard gradients exactly | More dispatch cycles, almost unchanged span | Keep the standard copy. Widths 16 and 47 lack device coverage. |

## Full TT-XLA inference baseline

Workbench `ce5b7d7`, reference Performance executor, batch 1, seed 7, BF16, HiFi4, FP32 accumulation, six-worker cap, one warm-up and three measured steps with NoC. Median device-step cycles. `567c3f3c` measured standard build `fd72f991da84` at levels 1 and 2 (`751defa6`, `253fc48c`). `ef10f069` repeated level 2 (`202d2c27`) then applied all six [performance sets](../patches/performance/README.md) in order: `compiler-controls`, `phase4-controls`, `matmul-activation`, `attention-permute`, `p1-nhwc`, `fp32-reload` (`586168e7`, build `af43a265d769`, patch hash `890c42290994`). Only the combined build requested `--conv-tuning both-buffers --conv-shards auto-grid`. Binary activation fusion stayed off.

| Model · input | Standard L1 | Standard L2 | Combined L2 | Saved vs L2 | Calls L2 → combined | Peak host GiB / reserved¹ |
|---|---:|---:|---:|---:|---:|---:|
| Tiny CNN · 8×8 | 46,552 | 47,348 | 47,348 | 0% | 9 → 9 | **3.26 / 3** |
| Tiny MLP · 128 | 18,687 | 23,926 | 22,533 | 5.82% | 10 → 9 | **3.26 / 3** |
| AlexNet · 224×224 | 668,214 | 823,405 | 630,302 | 23.45% | 46 → 45 | 5.10 / 9 |
| ResNet-18 · 64×64 | 1,461,937 | 1,299,104 | 357,556 | 72.48% | 235 → 131 | 5.77 / 6 |
| Residual CNN · 16×16 | 65,703 | 64,604 | 64,422 | 0.28% | 15 → 15 | 3.29 / 4 |
| Encoder-decoder CNN · 32×32 | 54,903 | 58,098 | 57,735 | 0.62% | 24 → 24 | 3.31 / 4 |
| Simple Transformer · 32×64 | 63,111 | 2/3 timed | 54,740 | Inconclusive | 32 → 28 | 3.69 / 4 |
| ViT · 32×32 | 188,863 | 186,029 | 154,221 | 17.10% | 65 → 55 | 3.87 / 4 |

¹ Maximum host RSS across both campaigns. Overruns affected standard Tiny CNN at L1 and Tiny MLP at both levels. All patched captures fit. Tracked peak live bytes fell from 66,217,916 to 25,009,180 on ResNet-18, rose from 210,944 to 270,336 on Transformer and were unchanged or lower elsewhere.

The seven fully timed L2 pairs totalled 2,502,514 → 1,334,117 cycles (46.69% fewer, sum of medians). Both controls missed one `BinaryNgDeviceOperation` timing on Transformer step 2. Across all eight, standard L1 → combined L2 totalled 2,567,970 → 1,388,857 (45.92% fewer). That comparison includes the level change: Tiny MLP, Tiny CNN and Encoder-decoder CNN used 20.58%, 1.71% and 5.16% more cycles respectively. The three [historical Focus](focus-results.md#shared-tt-xla-verification) L1 outputs and cycle medians matched exactly, although worker counts differed.

All 32 captures passed strict CPU checks with zero fallbacks. Matched model, fixture and CPU hashes; all eight `tt-profile compare` checks passed. ResNet-18 had the largest CPU relative L2 error (0.782% → 0.922% at L2). Recomputed [forward cosines](campaigns.md#numerical-checks) from all 32 saved captures had minima of 0.99997830 (L1), 0.99998006 (L2) and 0.99998141 (combined L2), all on ResNet-18. Inference only; no gradient or training cost evidence.

`tt-profile analyse` showed ResNet-18 TTNN permutations falling from 37 to one and reshapes from 37 to two. Both buffers were enabled on 20/20 ResNet-18 and 5/5 AlexNet convolutions. ViT gained two SDPA operations and Transformer one, at HiFi4/FP32. Tiny MLP lost one standalone ReLU. These are combined effects; individual gains, grid selection costs and eligible reloads remain unisolated.

**Decision: investigate further; keep all six opt-in.** All workloads passed inference checks. Cycle and memory changes above apply to the combination.

| Set | Evidence and limitation |
|---|---|
| `compiler-controls` | Both buffers active; incremental gain and L1 cost unknown. |
| `phase4-controls` | ResNet-18 used block and width shards; automatic ranking benefit unknown. |
| `matmul-activation` | Tiny MLP output exact, but combined L2 still trails standard L1. |
| `attention-permute` | ViT improved; incomplete Transformer control and higher tracked peak. |
| `p1-nhwc` | Fewer ResNet-18 permutations and lower tracked peak; several changes affect convolutions. |
| `fp32-reload` | Bias-free ResNet-18 convolutions present; actual reloads and isolated accuracy impact unverified. |

## Measured ResNet-18 inference

Best measured combination: native Conv + BatchNorm folding, both convolution buffers and binary activation fusion (`compiler-controls`), plus the [residual guard](operator-results.md#isolated-residual-guard) at 32 and 224. The traces show nine ReLUs fused into convolutions and eight into residual adds per step.

Median [device span](campaigns.md#measurement-limits) in cycles, including gaps. Level 2, D2M off, BF16, HiFi4, FP32 accumulation, batch 1, seed 7, full NoC, one worker, one warm-up and two measured steps. Control disables folding. All timed results passed eager CPU BF16 checks with complete timing and zero fallbacks. Weights are random and BatchNorm statistics initially neutral. Trained weights and hardware performance remain unverified.

| Input | Control | Native folding | Combined | Saved vs control | Saved vs native |
|---|---:|---:|---:|---:|---:|
| 32×32 | 1,099,942 | Shard error | 220,274.5 | 80.0% | — |
| 64×64 | 1,299,198.5 | 378,086 | 238,774.5 | 81.6% | 36.8% |
| 224×224 | 1,885,685 | 760,050 | 465,887 | 75.3% | 38.7% |

Suite suffixes: control `0e9e211b`, native `e08aada1` and `591521a8`, combined `48790883` and `2a061289`. These early captures lack peak host RSS and reservation records.

### Standard build confirmation

Use `--conv-multiply-fusion --const-eval --const-eval-cpu --no-d2m-fusion`. The [baseline sweep](../benchmarks/campaigns/resnet18-campaign.json) confirmed these standard build choices in `5740e31c`, suite `8632dd43`. Same model, inputs and precision as above, **six requested workers and three measured steps**. Compare within this table. All ten confirmations passed with zero fallbacks. The campaign stopped after the executor/fidelity screen.

| Input | Level 2 control (cycles) | Fastest confirmed folding | Cycles | Saved | Max relative L2 |
|---|---:|---|---:|---:|---:|
| 32×32 | 1,100,008 | Level 1 | 358,083 | 67.45% | 1.13% |
| 64×64 | 1,299,104 | Level 2 | 378,085 | 70.90% | 0.91% |
| 224×224 | 1,885,731 | Level 1 | 590,370 | 68.69% | 0.70% |

- **Folding:** Native folding matched custom P2 at 64 and 224. Six level 2 variants failed the 32×32 shard check (`3a1e3d27`).
- **Constants:** at 64×64, device vs CPU evaluation took 378,084 vs 378,086 cycles with 74 dispatches each, but capture time including warm-up was 697 vs 93 s (`d0e1959d`, `d2883f2d`). Disabling evaluation timed out at 32 and 64. The 224 full trace peaked at 19.00 GiB with device constants and 8.06 GiB without folding; see [current reservations](../models/src/tt_experiments/__init__.py).
- **D2M:** both 64×64 trials failed with grid or coordinate errors.
- **Executor and fidelity:** five 64×64 screens passed (`3e41ceb8`). Both executor modes recorded 209,085 cycles; HiFi3 and HiFi2 showed no advantage over HiFi4. Full confirmation was cancelled. Lazy execution, disabling AOTAutograd, constant input placement and reduced weights remain unverified. Keep different precisions and execution paths separate.

### Capture overhead

Screen and full traces use different instrumentation. At 64×64, native level 2 folding timed all 74 calls per step in both modes (`7d9c3a80`, `9a03bd44`). The 209,074-cycle screen and 378,085-cycle full trace also differ in step count.

[JIT reuse](../benchmarks/campaigns/jit-cache-validation.json) (`9866ef32`): stable runtime paths yielded 300/300 warm hits vs 0/300 on temporary paths. One-worker capture time fell from 72.00 s cold to 34.76 and 34.46 s warm at 209,085 cycles. Six warmed full traces took 691 s serially, 252 s with three workers and 246 s with six requested (five active), all at 378,085 cycles. All 25 passed (0.906% relative L2, zero fallbacks). Peak RSS was 4.17 GiB. These results used static scheduling. Adaptive throughput remains unmeasured.

## Correctness and training

Layout operations accounted for 77.2% of [ResNet-18 diagnostic cycles](operator-results.md#resnet-18-correctness-iteration-cost). Failed gradients exclude this run from rankings. [Focus backward costs](focus-results.md#focus-backward-costs) distinguish executor overhead, padding, sharding and reductions on passing workloads. See [historical evidence](evidence.md) for earlier experiments.
