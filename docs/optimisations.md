# Optimisation overview

These measurements use the [pinned stack](../revisions.lock) on Blackhole TT-Sim. Start with [native settings](#compiler-settings), then compare [optional patches](../patches/README.md#isolated-builds) against a matched standard build. Simulator cycles exclude host preparation.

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

## Crank inference candidates

The [three untested candidates](../patches/candidates/README.md#crank-performance-candidates) target spatial indexing, parameter tiling and pooled feature layout. The standard L1 inference traces `7558d7e0` (Crank) and `21feb26a` (XLA) used one cold BF16 step with device timing only. Both passed all seven models without fallbacks. Worker counts differed (one vs four); the traces identify costs and lowering differences, not measured candidate gains.

## Native kernel candidates

The [four opt-in replacements](../patches/candidates/README.md#native-replacements) use existing TT-NN shard-aware writes, strided matmul readers, automatic convolution slicing and direct unpadded readback. Workbench changes the writer, program selection or compiler lowering for each case. The optional [segmented halo extension](../patches/candidates/aligned-segmented-halo/README.md) also changes TT-NN weight planning and DRAM slice scheduling. Crank scatter has offline checks only. [Existing costs](roadmaps/kernel_improvements.md) describe the working controls.

Experiment `4cab2ffe` used aligned XLA Performance on Blackhole TT-Sim, snapshot `f5da59d3928a` at `39fc875` plus local edits, series `73a52998e153` and private build `6dd37c2d4c88`. Selection in order: `aligned-native-matmul`, `aligned-native-halo`, `aligned-segmented-halo`, `aligned-native-readback`. The 32×32 addition smoke test passed. The [MLP preset](../benchmarks/presets/transformer-mlp.json) uses level 2, BF16, HiFi4, FP32 accumulation, seed 7, one worker and one cold native training step. Device timing and NoC are off. No matched performance comparison was made.

| MLP input | Strict CPU | Parameter gradient cosine / norm ratio | Backward transposed A | Calls | Peak live bytes | Peak host RSS / reservation |
|---|---|---|---|---:|---:|---|
| Transformer 1×32×64 | Pass | 0.999992 / 1.000406 | Block-sharded L1, 2D multicast on both weight gradients | 53 | 212,992 | 0.78 / 5 GiB |
| ViT 1×64×64 | Pass | 0.999993 / 1.000299 | Block-sharded L1, 2D multicast on both weight gradients | 53 | 323,584 | 0.79 / 5 GiB |

Both MLPs passed all six tensors without fallbacks. The runtime IR and dispatch attributes confirm `transpose_a` on sharded inputs. Neither layer exercises the reuse readers, convolution halo handling or direct unpadded readback.

Standalone checks on the same build (runner `ee5cbc2bd917`) passed both halo fallback modes, the segmented geometry regression and readback FileCheck. **Native halo selection failed** on the Blackhole mock: three independent convolutions and a concat remained. The [missing compile definition](../patches/candidates/aligned-native-halo/README.md#validation-and-limitations) prevents this path from testing the proposed segmented gathers. No halo or readback device correctness claim follows from these compiler tests.

The [standalone runner](../patches/README.md#standalone-regressions) retried only the operator files with snapshot `6bafc7e5dc86`. All 38 direct BF16 matmul cases matched CPU exactly: 12 multicast A, eight reuse A, eight reuse B and ten multicast B. Earlier attempts `0795ddaabd4e` and `ee5cbc2bd917` stopped during operator collection because of Tracy setup. The first also used an incompatible XLA system descriptor. The results below apply to the combined XLA build only; cycles, NoC and standalone peak RSS were not measured.

| Candidate | Correctness and coverage | Performance and memory | Decision |
|---|---|---|---|
| Matmul | Both MLPs and four reader suites pass | MLP peaks above; remote reads and L1 staging costs unknown | Investigate cache reuse and attention backward before wider use. |
| Native halo | Native selection fails; fallback passes | Split remains; no measured saving | Investigate the decomposition build before device testing. |
| Segmented halo | Geometry passes; native execution unverified | Repeated gathers and writes may add work | Investigate after native selection works. |
| Readback | Compiler checks pass; device results missing | Tiled copy absent in IR; device traffic unknown | Investigate padded batches and exact device gradients. |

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

The seven fully timed L2 pairs totalled 2,502,514 → 1,334,117 cycles (46.69% fewer, sum of medians). Both controls missed one `BinaryNgDeviceOperation` timing on Transformer step 2. Across all eight, standard L1 → combined L2 totalled 2,567,970 → 1,388,857 (45.92% fewer). That comparison includes the level change: Tiny MLP, Tiny CNN and Encoder-decoder CNN used 20.58%, 1.71% and 5.16% more cycles respectively. The three [historical Focus](#shared-tt-xla-verification) L1 outputs and cycle medians matched exactly, although worker counts differed.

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

Best measured combination: native Conv + BatchNorm folding, both convolution buffers and binary activation fusion (`compiler-controls`), plus the [residual guard](#isolated-residual-guard) at 32 and 224. The traces show nine ReLUs fused into convolutions and eight into residual adds per step.

Median [device span](campaigns.md#measurement-limits) in cycles, including gaps. Level 2, D2M off, BF16, HiFi4, FP32 accumulation, batch 1, seed 7, full NoC, one worker, one warm-up and two measured steps. Control disables folding. All timed results passed eager CPU BF16 checks with complete timing and zero fallbacks. Weights are random and BatchNorm statistics initially neutral. Trained weights and hardware performance remain unverified.

| Input | Control | Native folding | Combined | Saved vs control | Saved vs native |
|---|---:|---:|---:|---:|---:|
| 32×32 | 1,099,942 | Shard error | 220,274.5 | 80.0% | — |
| 64×64 | 1,299,198.5 | 378,086 | 238,774.5 | 81.6% | 36.8% |
| 224×224 | 1,885,685 | 760,050 | 465,887 | 75.3% | 38.7% |

Suite suffixes: control `0e9e211b`, native `e08aada1` and `591521a8`, combined `48790883` and `2a061289`. These early captures lack peak host RSS and reservation records.

New targeted checks use the [experimental store](setup.md#checkout-and-output). Historical IDs here retain their original store and compiler identities. Use individual captures for comparisons; grouped history is a display summary.

## Compiler settings

Workbench verifies requested settings against the TT-XLA backend and PJRT plugin. Check emitted IR and device dispatches: graph shape, tile alignment and sharding determine which transformations take effect.

| Native capability | Defaults and constraints on the pinned stack |
|---|---|
| Optimisation level | Level 0 still permits pattern fusion. Level 1 adds convolution weight preparation; level 2 adds memory layout analysis. |
| Execution | [Benchmark tiers](../benchmarks/README.md#benchmark-tiers) use the ordinary executor by default. Custom profiles and suites default to the metadata interpreter for source attribution through StableHLO, TTIR, TT-NN and Tracy. Fusion can lose markers. See [training results](#focus-executor-confirmation). |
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

## Workbench optimisations

[TT-Crank](crank.md) supports eager dispatch and regional or full-graph compilation at level 0. [Shared backend verification](stack-alignment.md#shared-backend-verification) covers compiled ResNet-18 projection inference and Tiny MLP native backward on both frontends. Before consolidation, Blackhole BF16 checks passed Tiny MLP 1×32 inference in eager and compiled modes and native backward in eager mode. Dynamic MLP regional training (`f461f466`) crossed a Python `.item()` graph break and passed gradient checks with zero fallbacks. All 27 dispatches had timing and NoC data but lacked verified source links. Fusion remains unverified.

All eight [Crank correctness fixes](crank.md#candidate-decisions) are standard on the aligned series. [Native training checks](crank.md#native-training-integration) recovered all seven previously blocked training models on the initial combined build. These untimed checks establish execution and record strict numerical failures. They provide no speed comparison. The [ResNet-18 isolation](crank.md#resnet-18-isolation) measures each change. [Local checks](crank.md#local-batchnorm-and-relu-checks) distinguish correct BatchNorm arithmetic from changes in ReLU masks.

### Native Crank optimisation levels

The [pinned Crank backend](https://github.com/tenstorrent/tt-mlir/blob/7dfb85863cb481b0ff32476ad47ee984f671acff/tt-crank/src/engine/compile.cpp) passes `CompileOption.OPT_LEVEL` into TT-MLIR and hashes the resolved pipeline options into the compilation key. The aligned Crank build has `TTMLIR_ENABLE_OPMODEL=ON` and `TTMLIR_DISABLE_MOCK_DEVICE=OFF`. [TT-MLIR](https://github.com/tenstorrent/tt-mlir/blob/7dfb85863cb481b0ff32476ad47ee984f671acff/include/ttmlir/Dialect/TTNN/Pipelines/TTNNPipelines.h) enables the optimiser and convolution/multiply fusion at levels 1 and 2. Level 2 adds memory layout analysis. Above level 0, unset math fidelity and FP32 accumulation defer to TT-NN. Crank exposes `MATH_FIDELITY` and `FP32_DEST_ACC_EN` for explicit overrides.

[Upstream tests](https://github.com/tenstorrent/tt-mlir/blob/7dfb85863cb481b0ff32476ad47ee984f671acff/tt-crank/python/tt_crank/torch/testing.py) skip level 1 on TT-Sim. Both higher levels open the compiler's mock device. The [grid check](https://github.com/tenstorrent/tt-mlir/blob/7dfb85863cb481b0ff32476ad47ee984f671acff/lib/OpModel/TTNN/SingletonDeviceContext.cpp) aborts on disagreement with the runtime system descriptor. Crank `42b91d40:tiny_cnn` records a 13×10 grid (TTNN `grid = 10x13`). The stock P150 mock removes two of 14 columns. Aligned XLA `4288398c:tiny_cnn--train` uses the same simulator and SoC hashes and logs 13×10 in slow dispatch with the [verified descriptor](setup.md#compatibility). Crank resets `TT_METAL_RUNTIME_ROOT` at import. Control `ad18f875` (snapshot `8ac830fd3e93`, build `2e13c18afb1d`) prepared the corrected descriptor on the host but the container still used the stock file. Level 1 aborted on Tiny MLP forward before dispatch: the mock opened 12×10 against the registered 13×10 grid. Peak RSS was 0.25/3 GiB before the abort. No output, gradients or valid timing baseline.

The [worker](../scripts/crank.sh) binds the generated descriptor at Crank's actual TT-Metal path. It preserves slow dispatch and the native grid check. Unknown hashes and higher-priority descriptors stop the run. The launcher is part of the build receipt: `980b0527` skipped all workers before the receipt was refreshed. Comparing `2e13c18afb1d` with `e65ae2593663` showed only the launcher hash changed. All recorded compiler, simulator and runtime binaries, source pins, fixes, requirements and container image were identical.

**Verification.** Suite `9fee05ce` (snapshot `d2e2f9e42b69`, standard build `e65ae2593663`) ran the [Tiny MLP preset](../benchmarks/presets/crank-levels.json) on Blackhole TT-Sim v1.10.8. Compiled native training, 1×128, seed 7, one cold BF16 step per level, one worker, no timing or NoC. Model, fixture and eager hashes matched. No source changes, fallbacks, graph breaks or compilation cache hits.

| Level | Strict CPU tensors | Calls | Tracked peak bytes | Host RSS GiB / reserved |
|---|---:|---:|---:|---:|
| 0 | 6/6 | 19 | 378,880 | 0.56 / 3 |
| 1 | 6/6 | 19 | 378,880 | 0.56 / 3 |
| 2 | 6/6 | 54 | 395,264 | 0.58 / 3 |

`tt-profile compare` found exact agreement with level 0 for the output, four parameter gradients and input gradient at both higher levels. Parameter cosine against CPU was 0.99999947, norm ratio 1.000113, minimum cosine 0.99999940. Forward and backward artifacts recorded the requested levels. TTNN linear and matmul operations used HiFi4 and FP32 accumulation throughout. Only level 2 emitted width-sharded L1 layouts in both graphs, with `InterleavedToShardedDeviceOperation` in the trace. Cycle cost is unknown. The subsequent [level 2 Tune verification](model-correctness.md#tune-level-2-training-verification) compares six models and identifies a Crank encoder-decoder gradient regression. Regional execution remains unverified at higher levels.

The [standard level 2 fixes](crank.md#level-2-scatter-and-compiler-queries) keep the native optimiser enabled and reject split-row scatter output. The resulting full-row L1 layout restores the encoder gradients. Compiler query logging separates planning from execution, and transposed-convolution queries now retain the requested compute configuration. These correctness checks have no device timing.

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

### Capture overhead

Screen and full traces use different instrumentation. At 64×64, native level 2 folding timed all 74 calls per step in both modes (`7d9c3a80`, `9a03bd44`). The 209,074-cycle screen and 378,085-cycle full trace also differ in step count.

[JIT reuse](../benchmarks/campaigns/jit-cache-validation.json) (`9866ef32`): stable runtime paths yielded 300/300 warm hits vs 0/300 on temporary paths. One-worker capture time fell from 72.00 s cold to 34.76 and 34.46 s warm at 209,085 cycles. Six warmed full traces took 691 s serially, 252 s with three workers and 246 s with six requested (five active), all at 378,085 cycles. All 25 passed (0.906% relative L2, zero fallbacks). Peak RSS was 4.17 GiB. These results used static scheduling. Adaptive throughput remains unmeasured.

### Build isolation and reporting verification

Reference TT-XLA Performance, standard fixes, BF16, HiFi4, FP32 accumulation, seed 7, level 1. The original Tiny MLP 128 control `144a6be8` and isolated `3a5107cd` used one worker, one warm-up and three measured inference steps with NoC. All outputs matched exactly, all three steps were timed, and both recorded 32 events, 18,687 median cycles and zero fallbacks. Fixture, CPU reference, model and all ten artifact hashes matched. Only the stack script differed in the build records (`fd72f991da84` → `4dd05fa2ba63`). Peak RSS exceeded 3 GiB reserved: 3.26 and 3.24 GiB.

On `7dc306e`, two-worker [Focus](../benchmarks/README.md#benchmark-tiers) with `--include-inference` used one warm-up and one measured step without NoC. Ordered `4b173aeb` and `--overlap --async-reports` `378be9fb` passed all six checks each, including native gradients, with zero fallbacks and complete device timing. Both recorded these spans:

| Model | Inference cycles | Training cycles | Max RSS / reserved GiB, inference · training |
|---|---:|---:|---|
| Tiny MLP 128 | 16,846 | 83,219 | 3.26 / 3 · 3.28 / 3 |
| Residual CNN 16×16 | 36,436 | 198,063 | 3.26 / 3 · 3.32 / 5 |
| Simple Transformer 32×64 | 45,434 | 594,703 | 3.74 / 4 · 3.77 / 4 |

The ordered queues took 33.5 and 70.6 s (estimates 16 and 33 s), at 90.3% and 66.8% slot utilization. The shared queue took 43.2 s (estimate 41 s) at 81.0%, with verified report overlap. First passing inference arrived after 19.8 vs 8.9 s of scheduling. Campaigns took 153 vs 72 s including setup. Only the second had 100% JIT and fixture hits. The wall times cannot isolate the scheduler's effect. Rankings separate these modes.

An offline replay of ResNet-18 training `653fd93c` (level 2, NoC) on `601de6f` used 4.25 GiB peak process RSS vs 31.32 GiB originally (29.34 GiB reserved). Elapsed time was 14m42s vs 34m43s. Replay used one CPU math thread, a 16 GiB cgroup limit and zero swap. The manifest, 11,790 events and NoC values matched. Gradient cosines and norm ratios differed in the last digits; all pass/fail decisions were unchanged. Gradient failure and incomplete timing still exclude this capture.

## Correctness and training

### Aligned layout recovery

The [model matrix](model-correctness.md#aligned-tt-xla-execution-failures) exposed two layout problems on aligned TT-XLA `134bcef`. The [recovery campaign](../benchmarks/campaigns/aligned-layout-recovery.json) tested [empty tile validation](../patches/fixes/matmul-tiles/README.md) and [narrow readback](../patches/fixes/sharded-readback/README.md) on a single private build. Both are now [standard](stack-alignment.md#layout-and-filter-promotion). The campaign uses the standard selection for new checks. Failed controls have no usable timing baseline.

Campaign `c12453a8`, commit `349798b`, snapshot `0c7af6cc9ca9`, private build `6a85e0810fd6`, selection `72003bc8689e`. Aligned TT-XLA Performance on Blackhole TT-Sim, seed 7, four-worker cap, one cold BF16 step without timing or NoC. HiFi4 and FP32 accumulation verified on 41/41 applicable dispatches. No fallbacks. Base pins, model, inputs and eager CPU hashes matched the corresponding standard checks (`a76102df`).

| Workload · level | Standard → combined | Calls | Peak live bytes | Host RSS GiB / reserved |
|---|---|---:|---:|---:|
| AlexNet 224 inference · 1 | SIGFPE → pass, output cosine 0.999986 | 50 | 267,294,028 | 1.48 / 9 |
| AlexNet 224 inference · 2 | SIGFPE → pass, output cosine 0.999992 | 46 | 264,082,764 | 1.52 / 9 |
| Tiny CNN 8 training · 2 | Readback failure → pre-existing mismatch | 59 | 10,617,372 | 0.79 / 5 |
| Residual CNN 16 training · 2 | Readback failure → pre-existing mismatch | 70 | 10,941,308 | 0.81 / 5 |
| Encoder-decoder 32 training · 2 | Readback failure → pre-existing mismatch | 215 | 28,885,020 | 0.95 / 5 |
| Tiny MLP 128 training · 2 | Strict pass → exact match | 40 → 40 | 681,216 → 681,216 | 0.78 → 0.75 / 3 |

`588db6d6` and `1e399f76` recovered both AlexNet outputs; both also passed against level 0 `c556bd88`. `tt-profile compare` found exact agreement with all three available CNN outputs from `c256a61c`. That control lacks all gradients. Independently, all 16 CNN outputs and native gradients matched `4288398c` level 1 exactly, including [every strict failure](model-correctness.md#small-cnn-gradients). All six Tiny MLP tensors matched level 2. The failed controls cannot establish speedups.

The unpatched direct matmul tests both died with SIGFPE on incomplete M and N tiles. Both passed on the patched build, including valid tiled products. `sharded_readback.mlir` failed at widths 8, 16 and 47 before the fix. All five `DecomposeLayouts` files passed FileCheck after it. TTNN IR inserts `to_memory_config` before untilizing. Sharded-to-interleaved DRAM dispatches: Tiny CNN `1000448`, Residual CNN `3100672`, encoder-decoder `12087296` and `12130304`. Operator logs: `output/diagnostics/layout-recovery.Y8jPV4Wv/`.

### Aligned input filters

The [224×224 filter checks](../benchmarks/presets/aligned-input-filters.json) isolate the first convolution of ResNet-18 and AlexNet. The [halo guard](../patches/fixes/conv-halo-capacity/README.md) reuses the reference TTIR batch split. [Weight packing](../patches/fixes/conv-sliced-weight-packing/README.md) matches the actual row-major L1 slices. Both are now standard on the aligned backend.

`6a41524d` (standard `40f15703f4c6`) → `f9246e30` (private `dc89762a1ecd`) used snapshot `7266da0ce5ea` (`64ae27f`), one worker, seed 7, aligned TT-XLA Performance level 1 and one cold BF16 native step at HiFi4/FP32 without timing, NoC or fallbacks. Model, fixture and eager hashes matched within each pair. Selection `224d37e51869` adds the two convolution candidates after both layout guards. Compiler trees: TT-MLIR `949393734a9a`, TT-Metal `08b68be55901`. Both filters passed the provisional gradient rating but failed **strict elementwise weight-gradient checks**.

| Input filter | CPU weight cosine / norm ratio | Weight relative L2 | Calls | Tracked peak bytes | Host RSS GiB / reserved |
|---|---:|---:|---:|---:|---:|
| ResNet-18 · batch 2 | Missing → 0.999923 / 0.999739 | Missing → 1.244% | — → 59 | — → 80,396,248 | 1.00 (partial) / 30.94 → 1.00 / 31.23 |
| AlexNet · batch 1 | 0.032223 / 0.493180 → 0.999961 / 1.000063 | 110.07% → 0.885% | 49 → 77 | 47,408,176 → 47,190,400 | 0.98 / 30.94 → 0.93 / 31.23 |

The ResNet-18 control reproduced the 103,040-page failure and returned no gradients. Forward stayed identical; the recovered input gradient passed (cosine 0.999985). Three independent convolutions (`242688`, `251904`, `261120`) and concat `264192` produced the filter gradient. TTIR FileCheck failed the gradient and above-limit cases before the guard, then passed both TTNN and CPU fallback modes. Cycle cost is unknown.

The unpatched level 0 ResNet-18 filter `9ccba720` retained the three-image convolution. Row-major slices `34816` and `39936` fed `37888` and `43008`. With the same model, fixture and eager CPU hashes, input and weight gradients matched `f9246e30` exactly, including all 700 failing weight elements. Both forward outputs passed (maximum difference 0.00390625). Level 0 used 46 calls, 76,450,712 tracked peak bytes and 0.99/31.64 GiB host RSS. This is independent numerical evidence, not a matched cost comparison.

AlexNet's forward output, bias and input gradients were unchanged. The two tiled activation slices (`141312`, `146432`) have eight row-major channels. Packed weight rows fell from 96,800 to 24,640. The split build uses six sliced convolutions and concat `292864`. The exact 55×55 one-hot test improved from 6,493/7,744 errors to zero; the 3×3 control and both autograd checks passed. See `output/diagnostics/layout-recovery.Y8jPV4Wv/`. `tt-profile compare` against the broken tiled control found 22,187 weight elements resolved, 718 persistent (five worse), and five new failures. The additional level 0 control `c5e1078f` uses row-major input (`33792`, `38912`) with matching model, fixture, CPU reference and precision. It returned **identical** weight, bias and input gradients to the combined build. All 723 weight errors were present at the same positions and unchanged against this independent path. Forward differed by at most 0.00390625 and passed both checks. The row-major control used 51 calls, 46,135,228 peak live bytes and 0.92/31.61 GiB host RSS. The level changed, so this comparison establishes numerical agreement only.

**Packing isolation.** With only `aligned-sliced-packing` (`4237fe1d`, build `16f8c007aacd`, selection `615b61dc3e39`) the level 1 AlexNet filter retained identical backward TTNN runtime IR to `6a41524d`. Dispatches `144384` and `149504` now consume 24,640 packed rows. All four tensors matched `f9246e30` exactly, including the 723 discrepancies also present on level 0. Packing alone kept 49 calls, reduced tracked peak bytes from 47,408,176 to 47,190,400 and used 0.91/31.42 GiB host RSS. The combined build adds 28 calls at unchanged peak versus packing alone. Its split was unnecessary for execution of this particular filter.

Both paths record `fp32_dest_acc_en=1`, `packer_l1_acc=0` and BF16 output. `conv2d_op_program_factory_common.cpp` selects the output type for partials when packer accumulation is disabled. Rounding during long reductions is plausible but individual differences have not been attributed to a spill.

**Whole-model confirmation `077d3928`.** Same four-candidate snapshot, build and precision as `f9246e30`, one exclusive worker, one untimed native step. The corresponding standard level 1 controls used a four-slot queue with exclusive training. Fixture, model and CPU hashes matched. All 146 applicable calls used HiFi4/FP32. No fallbacks. See the [per-tensor findings](model-correctness.md#resnet-18-resolution-checks).

| 224×224 training | Standard → four candidates | Calls | Tracked peak bytes | Host RSS GiB / reserved |
|---|---|---:|---:|---:|
| AlexNet 0 | Pre-existing mismatch, all 18 tensors identical | 346 → 358 | 1,558,658,272 → 1,558,658,272 | 3.07 / 30.71 → 3.07 / 31.70 |
| AlexNet 1 | SIGFPE → 15/18 strict failures | 338 | 1,569,581,836 | 3.12 / 31.70 |
| AlexNet 2 | SIGFPE → 15/18 strict failures | 401 | 1,648,611,092 | 3.23 / 31.70 |
| ResNet-18 1 | Page limit → 61/64 strict failures | 2,483 | 5,915,353,904 | 7.86 / 31.70 |

The recovered ResNet-18 filter dispatches `3916800`, `3926016` and `3935232` used 100,352 packed rows. AlexNet used 24,640 packed rows on all three levels. Level 0 preserved the original discrepancies. Standard AlexNet 1/2 and ResNet-18 1 lacked gradients, so attribution of the remaining whole-model errors is inconclusive.

### Startup and convolution candidate checks

Independent reference-stack trials on Blackhole TT-Sim, before promotion: TT-XLA `450c5159`, TT-MLIR `b6dd78e0`, TT-Metal `7abf5547`, simulator `8cad2b0c`. Level 2 native BF16 training, HiFi4/FP32, one worker and seed 7. Model, fixture and eager hashes matched within pairs. No source changes or CPU fallbacks. Cold checks used one step without device timing. The timed pair used one warm-up and three measured steps without NoC. TT-XLA 02 and TT-MLIR 09 were promoted on the reference stack. The [padding fix](stack-alignment.md#backend-ports) also has an aligned implementation.

| Candidate / workload | Strict CPU checks | Median device span cycles | Peak host GiB (reserved) | Decision |
|---|---|---|---|---|
| [Tracy setup](../patches/fixes/tracy-env-init/README.md) · encoder-decoder 32×32 Performance `bf865822` → `3dab35e0` | Pre-existing mismatch: 8/8 tensors identical, 54 unchanged failures | Untimed | 0.93 → 0.95 (5) | Promoted for import ordering only. The crash rate is unknown. |
| [Conv2d padding](../patches/fixes/conv-padding-order/README.md) · ResNet-18 stride-2 3×3, 8×8 Diagnostics `c3ddfec2` → `0bf5a01f` | Pass: 12/12 tensors identical, complete timing | 736,448 → 736,448 (0%) | 3.64 → 3.62 (8) | Promoted for query geometry. Mock runtime-cost tests remain inconclusive. |
| [Halo capacity](../patches/fixes/conv-halo-capacity/README.md) · AlexNet input filter 224×224 Performance `d6b4373d` → `bce25f39` | Inconclusive attribution: control stopped before gradients; candidate weight gradient failed | Untimed, invalid control | 0.88 (30.90, incomplete) → 0.99 (30.97) | Halo alone exposes the TT-NN packing defect. See [combined verification](#sliced-convolution-verification). |

**Independent operator check:** [Sliced weight packing](../patches/fixes/conv-sliced-weight-packing/README.md) corrected TT-NN's weight block sizes in all six failing P150 mock cases and preserved six controls. On Blackhole TT-Sim, 55×55 one-hot errors fell from 6,493/7,744 to zero. The 3×3 control remained exact. Untimed.

**[Combined layer verification](../patches/fixes/conv-halo-capacity/README.md#combined-layer-verification):** `15e4defb` passed all strict `alexnet_filter` checks with both candidates. Weight-gradient relative L2 error fell from 110.06% to 0.139% versus CPU. Dispatch count and tracked peak live memory were unchanged. Untimed.

**Standard verification:** Workbench `7948040`, build `bc20776d600a`, TT-XLA `f62bbc46` and TT-MLIR `991ad129`, no optional sets. Both captures matched their original settings, model, fixture and CPU reference hashes, with stable sources, verified HiFi4/FP32 and zero fallbacks. `tt-profile compare` found exact agreement with both the original control and individual candidate for each workload.

- ResNet-18 layer `1b556bde`: strict pass, 12/12 tensors, 36/36 timed calls per measured step, 736,448 median span cycles, parameter gradient cosine 0.999997 and 3.58/8 GiB peak host RSS/reserved. The new compiler revisions form a separate ranking group.
- Encoder-decoder `26964af9`: Tracy capture and shutdown completed, 215 dispatches, 0.94/5 GiB peak host RSS/reserved. All eight tensors matched; the same 54 gradient elements failed strict CPU checks. This untimed capture remains excluded from rankings.

### Sliced convolution verification

Blackhole TT-Sim, reference TT-XLA Performance level 2, BF16, HiFi4/FP32, native training, 1×3×224×224, seed 7. One cold step, one worker, no NoC. Both experiments used committed snapshot `6d79f11859a1` (`e8be9a0`), build `cd81966b70b2` and series `b5ed951bf596` (`conv-halo-capacity` then `conv-sliced-weight-packing`). Sources stayed stable; zero fallbacks.

| Workload | Strict CPU result | Device span | Calls | Tracked peak live bytes | Peak host / reserved GiB |
|---|---|---:|---:|---:|---:|
| [Input filter](../patches/fixes/conv-halo-capacity/README.md#performance) `dc6cf370` | Pass, 4/4 tensors | 7,141,228 cycles | 82/82 timed | 47,778,048 | 3.41 / 10.71 |
| AlexNet `5284537d` | Mismatch, 15 gradients failed | Untimed | 401 | 1,648,611,092 | 3.19 / 10.80 |

All 8 and 26 applicable dispatches respectively used HiFi4/FP32. The filter matched `15e4defb` exactly. The two fixes restore execution and correct the isolated gradient.

**Standard verification:** `6063becc`, committed snapshot `118c273e6ce9` (`5ac4203`), build `c94b2f3b965e`, TT-MLIR `b2311a2a`, TT-Metal `bb88f3fe`, no optional sets. Both compiler trees matched the tested patch trees. The `alexnet_filter` profile, model, fixture and CPU reference matched `dc6cf370`. Strict checks passed and `tt-profile compare` found zero difference in all four tensors. The standard build repeated the 7,141,228 cycle span, 82/82 timed calls, 47,778,048 B tracked live peak and zero fallbacks. Peak host RSS was 3.44/10.13 GiB. This verifies integration; the pre-fix build could not execute backward for a speed comparison.

#### AlexNet backward errors

`5284537d` passed forward (0.312% relative L2). The first failing saved gradients in backward order belong to `classifier.3`. Relative L2 measures the norm of the difference divided by the CPU tensor's norm. Each tensor must meet both the 4% limit and the elementwise tolerance.

| Backward order | Weight error | Bias error |
|---|---:|---:|
| `classifier.5` · output | 0.45% | 0% |
| `classifier.3` | 4.63% | 4.61% |
| `classifier.1` | 5.67% | 5.65% |
| `features.10` | 8.84% | 7.90% |
| `features.8` | 11.78% | 11.22% |
| `features.6` | 13.26% | 12.60% |
| `features.3` | 13.94% | 12.30% |
| `features.0` · input filter | 22.04% | 14.60% |

The input gradient (`x.grad`) also failed at 22.07%. Only four individual elements exceeded the elementwise tolerance, all in the two hidden classifier biases. The other 13 failures were relative L2 alone. Parameter cosine was 0.998580 and norm ratio 0.999039 (quality warning). The capture stays excluded from rankings.

In backward TTIR the output bias `%5` sums the supplied output gradient. Its local sharded writer (`42203136`) returned the exact CPU result. The next bias `%11` instead sums the result of a matrix multiply `%9` (`42212352`) gated by the last hidden ReLU `%10`. With one image the batch sum should preserve that vector. A small forward difference near zero can switch a ReLU gradient between zero and its full incoming value. This could amplify an error even when logits agree closely. The capture lacks activation probes, so it cannot distinguish a changed mask from a matmul or reduction error. Both hidden gradients are computed before the input filter's weight gradient.

**Attribution:** standard `ba0caf44` and `5284537d` had identical backward TTIR and saved first forward output. The standard build stopped before returning any gradient (6.48/29.12 GiB host RSS, partial). The saved [alternative contraction](../patches/archive/candidates/large-filter-gradient/README.md#validation-results) `8a493567` used the same model, inputs, seed, CPU reference and limits, but older compiler revisions, Diagnostics, different options and full traces (26.33/30.62 GiB). It provides independent numerical evidence, not a matched standard timing or attribution control.

`tt-profile compare` against `8a493567` found 16/18 tensors identical, including 14 failing gradients. Across all tensors there were zero new or worsened elementwise failures. Four existing classifier bias discrepancies were unchanged; 866 in the final classifier bias cleared. The other changed tensor, `features.0.weight.grad`, differed by 0.143% relative L2 between implementations. Its CPU error was 22.043% → 22.039%; neither version had elementwise failures there. See [graph evidence](../patches/fixes/conv-halo-capacity/README.md#full-alexnet-backward).

**Decision:** promoted TT-Metal 08 for sliced input packing and TT-MLIR 10 for cross-image halo capacity on reference TT-XLA and subsequently on [both aligned frontends](stack-alignment.md#layout-and-filter-promotion). The tested halo path requires both. Attribution of the whole-model mismatch against the pre-promotion standard build remains inconclusive.

### Focus training baseline

[Focus](../benchmarks/README.md#benchmark-tiers) campaign `2026-12-28_00-33-06Z_benchmark-focus_88d5bf76`, suite `47a3690d`, Workbench `cd9370a`, reference TT-XLA standard build `106d12b8`. Diagnostics (`--tt-mode metadata`), no optional patches. Batch 1, seed 7, BF16, metadata executor, level 0 requested, HiFi4 and FP32 accumulation observed on applicable dispatches. Three parallel workers, one warm-up and one measured native training step, device timing without NoC. The campaign took 76 s including setup.

| Model · input | Forward cycles | Backward cycles | Step cycles | Timed calls | Gradient cosine | Norm ratio | Max relative L2 | Peak RSS / reserved GiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Tiny MLP · 128 features | 16,685 | 126,733 | 144,498 | 39/39 | 0.99999946 | 1.000008 | 0.212% | **3.28 / 3** |
| Residual CNN · 16×16 | 61,628 | 412,788 | 475,528 | 70/70 | 0.99999258 | 0.999567 | 0.504% | 3.31 / 5 |
| Simple Transformer · 32 tokens × 64 features | 159,799 | 833,796 | 994,674 | 420/420 | 0.99996477 | 0.998459 | 2.336% | 3.84 / 4 |

Step span includes the gap between phases. All three pinned controls passed strict CPU BF16 and [parameter-gradient checks](campaigns.md#numerical-checks) with zero fallbacks. Tiny MLP exceeded its reservation by 0.28 GiB. These single-step results support [matched comparisons](campaigns.md#tier-comparisons); they do not measure convergence or run-to-run variability.

### Focus training levels

[Campaign `5ea71dc6`](../benchmarks/campaigns/focus-training-levels.json), Workbench `4895427`, reference TT-XLA `106d12b8`, Performance executor, standard build, batch 1, seed 7, BF16, HiFi4 and FP32 accumulation. Three workers, one warm-up and three measured steps without NoC. Median training step span in cycles. Levels 1 and 2 use the [13×10 compiler mock descriptor](../projects/profiler/src/profiler/op_model.py); level 0 skips the optimiser, so Workbench ranks it separately.

| Model · input | Level 0 `c31eee02` | Level 1 `9a8a89e5` | Level 2 `5ba0136f` | Best saving vs 0 | Peak RSS at 0 / 1 / 2 (reserved GiB) |
|---|---:|---:|---:|---:|---:|
| Tiny MLP · 128 | 83,147 | 83,147 | 100,194 | 0% | **3.28 / 3.28 / 3.30 (3)** |
| Residual CNN · 16×16 | 475,502 | 198,070 | Shard error | 58.3% | 3.31 / 3.32 / 3.32 (5) |
| Simple Transformer · 32×64 | 627,198 | 594,909 | Mismatch | 5.1% | 3.69 / 3.85 / 3.82 (4) |

Level 1 matched or improved every model. The [tiers](../projects/profiler/src/profiler/tiers.py) use it across models, including the MLP tie. All seven timed results passed strict CPU BF16 and gradient checks with complete timing and zero fallbacks. Selected gradient cosines were 0.99999946, 0.99999264 and 0.99996477 respectively in table order. Tiny MLP exceeded its reservation at all levels.

At level 1 the CNN IR prepares convolution weights for tiled inputs. The four backward interleaved-to-sharded calls fell from 237,515 to 2,851 cycles on measured step 1. Transformer backward uses native head concatenation and five fewer reshape calls. Level 2 added memory conversions to Tiny MLP (25 → 38 dispatches), rejected the CNN's 32×16 physical shard and failed Transformer gradients (cosine 0.90690, norm ratio 0.90931, 344/346 calls timed per step). Neither failure had a fallback or a usable step span.

### Level 2 Transformer gradients

Reference TT-XLA Performance, batch 1, seed 7, BF16, HiFi4 and FP32 accumulation. Full `5adf0a36` standard suite `ba0caf44` reproduced the Simple Transformer 32×64 failure from `5ba0136f` on all three measured steps with matching model, fixture and CPU reference hashes. All 72 applicable dispatches used the requested precision. Forward cosine was 0.999991, parameter cosine 0.906902 and `block.mlp.0.weight.grad` cosine 0.482300 (relative L2 87.64%, limit 4%). Dispatch `4649984` used a transposed block-sharded L1 left operand. Level 1 `91bc796b` used interleaved DRAM with the same transpose and passed (weight cosine 0.999978). [Binary activation fusion](#fusion-experiments) affects `block.mlp.2.weight.grad` separately.

ViT 32×32 (64 tokens) had forward cosine 0.999980 and parameter cosine 0.060936 on measured step 1. The two first MLP weight gradient norms were 79.79× and 73.24× the CPU norms, with near-zero cosine. Both bias cosines exceeded 0.99997. Seven affected weights share the transposed reader: both MLP weights and the attention projection in each block, plus the embedding. Five smaller gradient failures remain unexplained. Peak RSS exceeded 4 GiB reserved for each control: 4.02 GiB for Simple Transformer and 4.46 GiB for ViT. See the [isolated MLP checks](#transpose-layout-checks) for measured peaks on aligned TT-XLA.

PJRT enables `experimental_enable_permute_matmul_fusion` by default. `PermuteMatmulFusionPattern` folds the last-two-axis swap into `transpose_a`. `MatmulOp::getOpConstraints` passes it and the layouts to the op model. ViT specifies 2D multicast in TTNN IR; Simple Transformer leaves selection to TT-NN. Both use the same reader. In `matmul_multicore_reuse_mcast_2d_program_factory.cpp` the interleaved reader gets transpose strides. For block sharding with `transpose_mcast=false`, the factory assigns sender IDs by logical x within each output row. `reader_bmm_tile_layout_in0_sender_receiver_padding_block_sharded.cpp` selects by reduction block and reads the local shard.

For `blocks.1.mlp.0.weight.grad`, ViT dispatch `10223616` placed 32×64 shards of the 64×128 gradient on physical x=1–2, y=2–3. Matmul `10224640` multicast 4,096 bytes each from (1,2), (1,3), (1,4) and (1,5) on NoC 1. Two senders lie outside the input grid. The trace cannot establish tile values. The [operator test](../patches/fixes/matmul-transpose-shards/tt-metal/tests/test_matmul_transpose_shards.py) predicts tile starts **1, 129** for tiles (0,0) and (1,0), versus **1, 33** if the first sender reads local tiles (0,0) and (0,1). Attribution is unconfirmed.

Host pytest checks the exact BF16 oracle. For device checks, mount the test in the reference TT-Metal `tests/ttnn/unit_tests/operations/matmul/` directory in a disposable Blackhole TT-Sim container. Use the standard build and `TEST_TTNN_TRANSPOSE=1 pytest -k mcast_left_operand` on the mounted file so pytest loads TT-Metal's `device` fixture. On the aligned build, `TEST_TTNN_TRANSPOSE=guard` requires the specific validation error for multi-tile fused shards and exact results on the other paths.

### Focus native option searches

Workbench `c79be0c`, standard reference build `106d12b8`, same Focus shapes, BF16, HiFi4, FP32 accumulation, batch 1, seed 7. Three workers, one warm-up and one measured step without NoC. Compare within each mode.

- [Training `b09f9b8f`](../benchmarks/campaigns/focus-xla-training.json): placing constant inputs on device while retaining CPU constant evaluation changed level 1 step cycles from 83,219 to 83,163 (MLP), 198,063 to 186,459 (CNN) and 594,703 to 592,916 (Transformer). CNN backward dropped from 46 to 44 calls. Disabling constant evaluation or moving evaluation itself to device nearly doubled CNN cycles. Disabling composites slowed Transformer training by 6.5%. D2M hit an allocation assertion in Transformer `GenericFusion` (fallback count unknown). The other 29 passed CPU and gradient checks with complete timing and zero fallbacks.
- [Inference `75a4dd29`](../benchmarks/campaigns/focus-xla-inference.json): 52 screens passed CPU checks with zero fallbacks; the two level 2 Transformer screens timed only 31/32 calls. Disabling composites removed three native LayerNorms and raised Transformer cycles from 45,434 to 182,310. Disabling AOTAutograd, using metadata or lazy execution, or enabling D2M gave no material gain. Host NHWC packing on the CNN removed the first permutation (36,436 → 31,103 cycles at level 1, excluding CPU packing). It requires image inference.
- All 12 inference confirmations passed. Three measured steps with NoC: level 0 → level 1 median cycles were 18,687 → 18,687 (MLP), 107,414 → 65,703 (CNN), 82,195 → 63,111 (Transformer). Level 2 reached 64,604 on the CNN. Small screening gains from disabling transpose fusion or constant evaluation on the Transformer disappeared. Neither search showed a benefit from disabling FX fusion alone or enabling DRAM saving.
- Peak RSS exceeded 3 GiB on MLP training (3.28 GiB), MLP inference and CNN inference screens (3.27 GiB each). CNN training stayed within 5 GiB; CNN inference confirmations and Transformer captures stayed within 4 GiB.

### Shared TT-XLA verification

[Campaign `5f1a0051`](../benchmarks/campaigns/focus-xla-verification.json) on Workbench `a231b37`, reference TT-XLA standard build `106d12b8`. Performance executor, batch 1, seed 7, BF16, HiFi4, FP32 accumulation, one worker, one warm-up and three measured steps with NoC. Inputs and CPU references matched within each model and mode. Median device spans in cycles. **Device inputs** changes only `const_eval_inputs_to_system_memory` to false at level 1; constant evaluation still runs on CPU.

| Model · input | Mode | Level 0 | Level 1 | Device inputs | Level 1 saving vs 0 | Max RSS / reserved GiB |
|---|---|---:|---:|---:|---:|---:|
| Tiny MLP · 128 | Inference | 18,687 | 18,687 | 18,693 | 0% | **3.27 / 3** |
| Residual CNN · 16×16 | Inference | 107,414 | 65,703 | 65,703 | 38.8% | 3.34 / 4 |
| Simple Transformer · 32×64 | Inference | 82,195 | 63,111 | 63,111 | 23.2% | 3.76 / 4 |
| Tiny MLP · 128 | Training | 90,266 | 90,266 | 90,296 | 0% | **3.29 / 3** |
| Residual CNN · 16×16 | Training | 1,269,076 | 416,557 | 401,468 | 67.2% | 3.96 / 5 |
| Simple Transformer · 32×64 | Training | 885,735 | 807,438 | 805,414 | 8.8% | 3.99 / 4 |

Level 1 reduced the sum of the three model medians by 29.2% in inference and 41.5% in training. All 18 captures passed strict CPU checks with complete timing and zero fallbacks. Both level 1 settings produced identical outputs and gradients at every step. Training parameter cosine / norm ratio: MLP 0.99999946 / 1.000008, CNN 0.99999264 / 0.999614, Transformer 0.99996477 / 0.998459. MLP exceeded its reservation in every capture.

Keep system-memory inputs as the shared default. Device inputs removed two CNN and one Transformer backward layout calls, saving 3.62% and 0.25% of training span respectively. They added 30 training cycles and six inference cycles on MLP and provided no inference gain. The alternate placement stays available via `--no-const-eval-inputs-to-system-memory`.

### Fusion experiments

Workbench `bf67d45`, reference TT-XLA Performance, level 1, seed 7, BF16, HiFi4 and FP32 accumulation requested. Standard build `106d12b8` vs the [combined experiments](../patches/performance/README.md#activation-and-attention-fusion) on build `e63e56ce` (patch hash `fb6fe1a0`). The `binary` trial additionally enabled elementwise activation fusion. No defaults changed.

[ResNet-18 `f29dc50a`](../benchmarks/campaigns/resnet18-fusion.json), 32×32, one cold step, one worker, no NoC. Inference passed with identical outputs and complete timing. Standard and fusion both took 856,890 cycles. Binary fused eight residual ReLUs, reducing calls from 221 to 213 and cycles to 845,599 (1.32%). All three training attempts failed before backward dispatch: `ttnn.conv_transpose2d` validation required a missing `weights_dtype`. No training span or gradient result. No reported fallbacks. Maximum RSS was 4.00/6 GiB for inference and 7.40 GiB for training (reservations ≥28.94 GiB).

[Focus `bfde2402`](../benchmarks/campaigns/focus-xla-fusion.json), three workers, one warm-up, cycle-only. All 18 captures had complete timing and zero fallbacks. Only binary Transformer training failed: `block.mlp.2.weight.grad` relative L2 was 4.044% (limit 4%) on every step despite overall parameter cosine 0.999566. The switch fused GELU, three reciprocal square roots, erf and exp; the individual source of error is unresolved. MLP and CNN inference exceeded 3 GiB (peaks 3.26 and 3.25 GiB); training peaked at 3.28/3 and 3.32/5 GiB. Transformer stayed below 4 GiB.

**Single-worker confirmation without the binary switch.** Matched fixtures, one warm-up and three measured steps with NoC. Inference `e76a597a` → `d0d4e098` confirmed screens `7554dbb9` and `ab8f596a`. Training `53009f62` → `c34eff49` used the same settings with native backward. Median step spans:

| Model · input | Mode | Calls | Standard cycles | Fusion cycles | Saving | Peak RSS GiB (reserved) |
|---|---|---:|---:|---:|---:|---:|
| Tiny MLP · 128 | Inference | 8 → 7 | 18,687 | 17,309 | 7.37% | **3.26 → 1.10 (3)** |
| Residual CNN · 16×16 | Inference | 16 → 16 | 65,703 | 65,703 | 0% | 3.28 → 3.27 (4) |
| Simple Transformer · 32×64 | Inference | 25 → 21 | 63,111 | 42,299 | **Precision mismatch** | 3.76 → 3.75 (4) |
| Tiny MLP · 128 | Training | 25 → 24 | 90,266 | 88,956 | 1.45% | **3.29 → 3.27 (3)** |
| Residual CNN · 16×16 | Training | 64 → 64 | 416,557 | 416,557 | 0% | 3.82 → 3.81 (5) |
| Simple Transformer · 32×64 | Training | 266 → 266 | 807,438 | 807,438 | 0% | 3.95 → 3.96 (4) |

All 12 confirmations passed CPU checks with complete timing and zero fallbacks. Training tensors were identical across builds, with the same [gradient scores](#shared-tt-xla-verification). The sum of training medians fell 0.10% vs standard level 1 and 41.5% vs level 0. The MLP matmul program includes ReLU and preserves the FP32 → BF16 → FP32 rounding boundary. MLP inference was also exact. The low patched MLP inference RSS sample does not justify reducing its reservation.

Transformer inference dispatched fused GELU and one `SDPAOperation`. The original TT-MLIR runtime and op model passed no compute configuration to SDPA. TT-NN selected HiFi2 with FP32 destination accumulation off. CPU relative L2 was 0.432%, but precision differs and no speedup qualifies. Workbench originally checked precision only on matmuls and convolutions. The [updated checks](campaigns.md#comparability) exclude this capture from matched rankings. Training kept softmax probabilities and pre-activation values for backward.

### Fused attention precision

Workbench `0c29892`, standard build `106d12b8` vs `d3e01222` (patch hash `d6e5242a`). The same fusion sets with binary activation off, plus [sdpa-config](../patches/fixes/sdpa-config/README.md) and the now [retired SDPA precision control](../patches/archive/precision/sdpa-precision/README.md). Five compiler FileCheck runs passed. Current campaigns use the standard precision fix and omit both streaming stages. Reproduce the original builds from [saved snapshots on their original base](../patches/README.md#saved-selections).

[Focus `ed7a275c`](../benchmarks/campaigns/focus-xla-sdpa.json) used reference TT-XLA Performance level 1, BF16, batch 1, seed 7, one warm-up. All models shared HiFi4/FP32. Only fused SDPA varied. All 18 cycle-only captures and 12 single-worker NoC confirmations passed strict CPU checks with complete timing, matched fixtures and zero fallbacks.

**Simple Transformer inference, 32×64.** Device step span in cycles. Screens used three workers and one measured step; confirmations used three measured steps. CPU max absolute error was 0.03125 throughout.

| Attention | Screen | Confirmed median (range) | CPU relative L2 | Confirmation |
|---|---:|---:|---:|---|
| Unfused HiFi4/FP32 | 45,434 | 63,111 (63,096–63,174) | 0.4236% | `86b519e7` |
| Fused HiFi4/FP32 | 34,200 | **42,215** (42,211–42,222) | 0.4284% | `20401296` |
| Fused HiFi4/BF16 | 34,161 | 42,256 (42,246–42,281) | 0.4347% | `143ce1a7` |
| Fused HiFi2/BF16 | 34,198 | 42,299 (42,286–42,301) | 0.4319% | `07f78f9d` |

At matched precision the combined fusions saved **33.1%** vs level 1 and **48.6%** vs [level 0](#shared-tt-xla-verification). Calls fell from 25 to 21. IR replaced two matmuls, scaling and softmax with SDPA. The build also fuses GELU, so this comparison cannot isolate attention alone. Relative L2 vs standard was 0.2542%, max absolute difference 0.015625. Each trial's three SDPA dispatches matched its IR; all 18 other matmul dispatches retained HiFi4/FP32. TT-Metal's `sdpa_program_factory.cpp` selects legacy compute for FP32 accumulation and streaming v2 otherwise. Both use `sdpa.cpp`. The fused medians differed by ≤0.2% and the screen ordering changed. Keep HiFi4/FP32.

All three patched confirmations reproduced Tiny MLP 128 at 17,309 cycles (standard 18,687) and Residual CNN 16×16 at 65,703 (unchanged). At matched precision their outputs were identical to standard. The sum of Focus inference medians fell to 125,227 cycles, **15.1%** below level 1 and **39.9%** below level 0.

**Native training**, three workers and three measured steps without NoC: MLP 83,147 → 81,897 cycles (1.50%), CNN 198,070 and Transformer 594,909 unchanged. Every saved output and gradient matched the control; parameter cosines and norm ratios vs CPU matched [prior verification](#shared-tt-xla-verification). No training graph dispatched SDPA, so the streaming overrides were tested only in inference. No convergence measurement.

Peak host RSS: MLP exceeded 3 GiB in standard inference (3.26 GiB) and both training captures (up to 3.27 GiB). CNN screens exceeded 3 GiB (up to 3.25 GiB); CNN confirmations and training stayed within 4 and 5 GiB. Transformer stayed within 4 GiB. [ResNet-18 `75fdfb4a`](../benchmarks/campaigns/resnet18-sdpa.json) repeated the 32×32 regression check: both builds passed inference with identical outputs, 221 timed calls, no fallbacks and 856,890 cycles. Both training runs hit the same missing transpose-convolution `weights_dtype` before backward, with no gradient or timing result. RSS peaked at 3.98/6 GiB in inference and 7.40/26.97 GiB in training.

### SDPA config validation

Workbench `fb14c22`, reference TT-XLA Performance level 1, BF16, seed 7, HiFi4/FP32. Compared the previous fusion build `e63e56ce` (compiler controls, matmul activation, attention permutation) with `92fed96d` adding only `sdpa-config` (series `fe8b19cf`). Three FileCheck modes passed. The promoted reference series plus those three fusion sets produces the same TT-MLIR tree `87da349b`. Fusion remains opt-in.

- **Transformer 32×64 inference:** three-worker, one-step screens `ab8f596a` → `45f692df` showed HiFi2 with FP32 off → HiFi4/FP32, 34,198 → 34,200 cycles. Different arithmetic precludes a speed comparison. CPU relative L2 improved from 0.432% to 0.428%, max absolute error 0.03125 on both. Single-worker, three-step confirmation `02cd870a` matched `20401296` exactly, including the warm-up output. All three SDPA and 18 other matmul dispatches used HiFi4/FP32. Median 42,215 cycles vs 63,111 unfused (`86b519e7`), the same combined 33.1% saving.
- **Focus training:** `53c6a515` → `7c2d355c`, three workers, three measured steps. All 120 saved tensors including warm-up matched exactly. No fused SDPA. MLP, CNN and Transformer medians stayed at 81,897, 198,070 and 594,909 cycles. All Focus checks passed, complete timing, zero fallbacks. Peak RSS exceeded 3 GiB for MLP training (3.27 GiB), CNN screens (up to 3.24 GiB) and the standard MLP confirmation (3.26 GiB). Transformer stayed within 4 GiB.
- **ResNet-18 32×32:** `7384ab94` → `acd16ccb`, one cold step, one worker. Inference matched exactly at 856,890 cycles with no fallbacks (3.98/6 GiB). Both training runs failed on the same missing `weights_dtype` before gradients (partial peaks 7.30/28.95 and 7.18/30.36 GiB).

### Level 1 fusion and layout

The opt-in [activation and attention experiments](../patches/performance/README.md#activation-and-attention-fusion) target the unfused operations below. The counts in this section are from the standard build.

`tt-profile analyse SUITE:MODEL --step 1` for suites `18788a14` (inference) and `91bc796b` (training). Counts below cover one forward pass per model. Training includes the extra dispatches required to save backward inputs.

| Pattern across Focus | Inference | Training forward | Evidence |
|---|---:|---:|---|
| Bias expressed as a single `ttnn.linear` in IR | 7/7 | 6/7 | The first Transformer MLP projection has a separate bias add during training. |
| ReLU or GELU executed within the preceding device operation | 1/3 | 1/3 | Only the first CNN convolution includes ReLU. MLP casts to BF16 before ReLU. |
| Transformer LayerNorm | 3/3 | 3/3 | Three native LayerNorm dispatches. Backward is decomposed. |
| Fused scaled dot-product attention | 0/1 | 0/1 | Score matmul, scaling, softmax and value matmul remain separate. |

These counts cannot establish an overall fusion percentage. On the pinned stack:

- `TTNNFusing.cpp` registers ReLU for convolution. Its linear and matmul patterns require a direct, single-use input to GELU, SiLU or sigmoid. Tiny MLP has both a different activation and an intervening rounding cast.
- Transformer inference IR requests GELU on a linear op, but the selected matmul has `fused_activation=std::nullopt` and no user grid. TT-NN runs a separate `unary_chain` (`operations/matmul/matmul.cpp`, lines 355–360).
- The training graph returns the pre-bias matmul result and softmax probabilities for backward. Both have additional consumers, violating single-use checks in `TTIRFusing.cpp` and `TTIR/Transforms/Fusing/SDPAFusingPattern.cpp`. In inference the key permutation `[0,2,3,1]` also falls outside the latter's last-two-axis transpose pattern. The later TT-NN attention fusion pass defaults off.
- Binary activation fusion defaults off. None of the four inference adds or 16 training adds across Focus had post-activations. Only adjacent, eligible operations can benefit from the optional switch.

First measured step, full tracing. Layout and gap cycles are disjoint; [gaps](campaigns.md#measurement-limits) do not establish idle time.

| Model | Inference layout / gaps / span | Training layout / gaps / span |
|---|---:|---:|
| Tiny MLP | 6,601 / 7,599 / 18,699 | 38,513 / 25,955 / 90,272 |
| Residual CNN | 38,571 / 16,506 / 65,703 | 268,711 / 77,165 / 416,557 |
| Simple Transformer | 19,845 / 26,276 / 63,096 | 326,586 / 288,595 / 807,438 |

The CNN spent 148,915 cycles on six backward permutations. Transformer backward had 51 binary calls and 35 reductions. A separate native TT-NN `moreh_layer_norm_backward` exists, but expects tiled BF16 statistics; these graphs save FP32 statistics. The reference PJRT options do not expose a switch to select it. Metal trace replay requires fast dispatch; this TT-Sim setup uses slow dispatch.

### Focus backward costs

On the [Focus baseline](#focus-training-baseline), `tt-profile analyse` with `--step 1 --phase backward` reports dispatch costs for backward. Its span table still covers the whole step. With no overlap, subtracting the sum of backward dispatch durations from the backward span isolates gaps **within** that phase. These gaps cannot establish device idleness.

| Model | Backward dispatch cycles | Gap cycles | Layout cycles (within dispatches) | Matmul or convolution cycles |
|---|---:|---:|---:|---:|
| Tiny MLP | 94,337 | 32,396 | 58,350 | 2,139 |
| Residual CNN | 350,612 | 62,176 | 320,777 | 17,115 |
| Simple Transformer | 458,677 | 375,119 | 252,452 | 18,352 |

- **Tiny MLP:** six tilize-with-padding calls cost 50,811 cycles. Four additional `FillPad` calls cost 15,471 cycles.
- **Residual CNN:** four interleaved-to-sharded conversions cost 237,529 cycles. TTIR lowers both filter gradients to convolutions with the original batch as channels. Events 114 and 124 feed those convolutions: 8,192 rows of one BF16 value each are converted from interleaved DRAM to nine L1 shards of 928×8. The TT-NN row-major reader issues reads per row. The other two conversions have 256 rows of 32 values. Six permutations add 43,742 cycles.
- **Simple Transformer:** the three LayerNorm modules account for 153 of 348 backward calls and 151,172 dispatch cycles. Forward uses `ttnn.layer_norm`; backward emits separate reductions, casts and elementwise operations.

The [worker](../projects/profiler/src/profiler/worker.py) calls `backward` once. TT-XLA's metadata executor synchronises output tensors before the worker's phase sync. Tiny MLP and Simple Transformer export a second backward graph (`g2`) repeating gradient work from `g1`. Its four MLP and 17 Transformer outputs correspond to the views and permutations returned by `tt_backward.py`. The CNN returns no such views and has no `g2`. The default executor uses `extract_compiled_graph` and emits only `g1` for backward. The experiment changes the executor and tagging together; it does not isolate the internal trigger for repeated execution.

Isolated executor change: standard suite `a2d11e0b` used the Focus preset with `--tt-mode default --optimization-level 0 --math-fidelity hifi4 --fp32-acc --workers 3 --no-patches`. Same build, fixtures and cycle-only capture settings. Backward calls fell from 31 to 17 for Tiny MLP and 348 to 195 for Simple Transformer. Residual CNN retained 50. Step spans were 83,219, 627,134 and 475,502 cycles respectively. All passed with complete timing, zero fallbacks and identical saved tensors across executors. Peak RSS was 3.28/3, 3.84/4 and 3.32/5 GiB respectively. Default execution lost dispatch source attribution.

### Focus executor confirmation

[Campaign `8e191d63`](../benchmarks/campaigns/focus-training-executors.json) on Workbench `a252c40`, same standard build, models, seeds and precision as the [Focus baseline](#focus-training-baseline). One worker, one warm-up and three measured training steps with NoC. Median device spans in cycles, metadata (`f4bb8197`) → default (`e0d171f3`):

| Model | Backward calls | Backward span | Step span | Step reduction | Peak RSS GiB (reserved) |
|---|---:|---:|---:|---:|---:|
| Tiny MLP | 31 → 17 | 135,870 → 70,618 | 155,591 → 90,266 | 42.0% | **3.30 → 3.29 (3)** |
| Residual CNN | 50 → 50 | 1,143,964 → 1,143,956 | 1,269,072 → 1,269,076 | None (+4 cycles) | 3.96 → 3.96 (5) |
| Simple Transformer | 348 → 195 | 1,172,070 → 655,560 | 1,402,676 → 885,735 | 36.9% | 3.98 → 3.98 (4) |

All six captures passed strict CPU BF16 and gradient checks with complete timing and zero fallbacks. `tt-profile compare` found zero absolute error between executors for every saved output and gradient, including warm-up. Forward dispatch counts were unchanged. Default execution lost source links; keep executor results separate. The default stage reused a warmer JIT cache, so elapsed host times cannot isolate executor overhead.

### Aligned BatchNorm

Aligned TT-XLA `batchnorm_check`, BF16 2×32×1×1, one native training step against eager CPU. All three [captures](stack-alignment.md#matched-validation) used identical model, fixture and simulator hashes, with zero CPU fallbacks and no precision patches, device timing or NoC. Cosine and norm ratio cover the four parameter gradients.

| Suite · build | Checks passed | Cosine | Norm ratio | Peak / reserved GiB |
|---|---:|---:|---:|---:|
| Standard `5ed32399` · `5d8e3fd0` | 7/20 | 0.940126 | 1.090551 | 0.80 / 3 |
| Original candidate `ca8f8528` · `6f37f1f2` | 20/20 | 1 | 1 | 0.77 / 3 |
| [Explicit saved statistics](../patches/fixes/save-population-variance/README.md) `2692352a` · `b1972f07` | 20/20 | 1 | 1 | 0.78 / 3 |

Both standard training outputs matched, but both `ttnn.batch_norm_training` calls wrote `%1` and `%0`. The first running variance was 4 instead of 2; the second saved mean was 2 instead of 4. With the candidate, four distinct `ttnn.assign` buffers remained in runtime IR. All saved statistics, running buffers and gradients matched exactly. Only the second evaluation differed (maximum absolute error 0.0078125, within tolerance). These results cover the combined correction on this fixture only. `ca8f8528` used momentum 1 to identify saved statistics. The revised candidate marks StableHLO explicitly; the lowering and unmarked momentum-1 regressions pass. Both runtime calls in `2692352a` carried the marker and all 20 tensors matched `ca8f8528` exactly with `tt-profile compare`.

The unchanged Metal helper passed four public `ttnn.batch_norm` controls on the aligned simulator: BF16 7×3×23×23 at momentum 0, FP32 2×1×2×2 at 0.1, aliased affine buffers at 1 and BF16 5×8×32×32 inference. These exercise the public API independently of FlatBuffer dispatch. See the [CNN operator audit](stack-alignment.md#fix-audit) for isolated compiler and kernel checks. Operator timing and peak RSS were unmeasured.

### Aligned CNN layers

The following isolated comparisons and original combined block used pre-promotion bases. Reproduce them with their saved snapshots at `f8bfc6a` or `93f3e90` as recorded. New campaigns use the [aligned standard series](../patches/fixes/series.json).

Blackhole TT-Sim 1.10.8, [aligned TT-XLA](stack-alignment.md#configurations) Diagnostics level 0, native training, BF16, HiFi4, FP32 accumulation, D2M off, seed 7, one worker, no NoC. Model, fixture and eager CPU hashes matched per layer. No fallbacks or source changes. All four forward outputs were unchanged between builds and passed strict CPU checks.

[Cold checks](../benchmarks/campaigns/alignment-layers.json) `efa3c1b8`: one untimed step, standard `52e5fdad` → one candidate per layer. Errors are relative L2 against eager CPU BF16. All candidate checks passed.

| Layer · training input | Candidate · suite | Input gradient error | Weight gradient error | Host RSS control → candidate / reserved GiB |
|---|---|---:|---:|---:|
| ResNet-18 BatchNorm · 2×64×8×8 | `aligned-batchnorm` · `db358752` | 0.506% → 0.200% | 0.525% → 0.222% | 0.80 → 0.79 / 5 |
| ResNet-18 max pool · 2×64×16×16 | `aligned-pool-ties` · `54fb15d1` | **Fail** 2.585% → 0.131% | No weights | 0.75 → 0.77 / 5 |
| Decoder upsampling · 1×32×8×8 | `aligned-scatter` · `aec91d45` | **Fail** 142.398% → 0% | No weights | 0.80 → 0.79 / 5 |
| ResNet-18 projection · 2×256×2×2 | `aligned-conv-reader` · `174f3020` | 0.549% unchanged | 0.215% unchanged | 1.77 → 1.77 / 6 |

The pooling control failed elementwise (maximum error 1.21094 → 0.03125). Backward used indexed pooling. Upsampling reordered updates to `[2,3,0,1]` before flattening for scatter. Both layers lack parameters, so parameter quality is unavailable and the runs stay excluded from rankings. BatchNorm parameter cosine improved from 0.999995 to 0.999999 and norm ratio from 0.99821 to 0.99998. Projection cosine was 0.999998 and norm ratio 1.00002 on both builds. All three projection tensors matched exactly; this layer did not reproduce the [reader overflow](stack-alignment.md#fix-audit).

[Timed campaign](../benchmarks/campaigns/alignment-costs.json) `6a236782`: one warm-up and two measured steps, same builds and inputs. All six captures passed strict checks with complete dispatch timing. Median step spans include gaps. [Peak live](campaigns.md#measurement-limits) tracks allocations at dispatch timestamps and can miss scratch and circular buffers.

| Layer | Control → candidate suite | Median device cycles | Calls/step | Peak live bytes | Host RSS GiB |
|---|---|---:|---:|---:|---:|
| BatchNorm | `1099fd3d` → `2e48918d` | 277,824 → 274,827 (−1.08%) | 87 → 86 | 3,246,336 unchanged | 0.92 → 0.93 / 5 |
| Max pool | Failed control → `22ea7d9a` | 133,265.5 | 37 | 2,549,312 | 0.87 / 5 |
| Upsampling | Failed control → `8c72c2ec` | 873,708 | 60 | 5,500,224 | 0.88 / 5 |
| Projection | `9ffe4bd9` → `bed69c43` | 2,022,332.5 unchanged | 34 | 548,487,588 unchanged | 1.88 → 1.86 / 6 |

The single BatchNorm layer used `ttnn.save_batch_stats` and one fewer forward multiply. It does not measure buffer copies between shared layers. Projection matched on both measured steps and the warm-up. Pool and scatter costs are absolute: the failed controls were left untimed.

### Aligned ResNet-18 block

The [block preset](../benchmarks/presets/alignment-block.json) isolates `layer1.0` at 2×64×8×8 with the cold settings above. `--no-patches` selected the aligned control; the historical `f8bfc6a` preset selected eight sets (`3b964e5808a4`, build `84ab7a9a0b27`). The [ReLU probes](campaigns.md#relu-probes) added `--probe-relu '*'` to both and to the original BatchNorm-only build. Fixture `bf25721901ef` and base pins matched. No fallbacks.

**Strict CPU result:** Forward passed and all seven gradients failed on every build. The combined parameter aggregate passed, but elementwise failures remained even on tensors below 4% relative L2. No timing or ranking.

| Build | Plain / probe suite | ReLU 1 / 2 mask errors (each of 8,192) | Parameter cosine / norm ratio | Host RSS plain / probe GiB (6 reserved) |
|---|---|---:|---:|---:|
| Standard | `da7373b0` / `039eff56` | 4 / 18 | 0.973563 / 0.613224 | 0.86 / 0.85 |
| BatchNorm only | — / `935f01b5` | 4 / 18 | 0.997348 / 0.998956 | — / 0.86 |
| Combined | `e77cf07c` / `f8ccff61` | 0 / 5 | 0.999225 / 0.999238 | 0.84 / 0.84 |

Relative L2 against eager CPU BF16 (%), with probes:

| Tensor | Standard | BatchNorm only | Combined |
|---|---:|---:|---:|
| Output | 0.827 | 0.827 | 0.444 |
| `bn1.bias.grad` | 53.217 | 8.925 | 4.777 |
| `bn1.weight.grad` | 50.360 | 8.278 | 4.606 |
| `bn2.bias.grad` | 6.649 | 6.649 | 3.920 |
| `bn2.weight.grad` | 64.311 | 5.702 | 4.369 |
| `conv1.weight.grad` | 41.406 | 7.381 | 3.934 |
| `conv2.weight.grad` | 44.203 | 7.144 | 3.934 |
| `x.grad` | 31.433 | 7.183 | 3.899 |

**BatchNorm: pre-existing mask mismatch.** The control reused `%15, %14` for both updates. The candidate used four distinct writable buffers and marked both calls for saved statistics. `tt-profile compare` found identical inputs and outputs at both ReLUs, identical final ReLU local gradients and identical `bn2.bias.grad`. The other six gradients improved in maximum absolute and relative L2 error. The same forward discrepancy predates the fix. Full attribution of the remaining upstream gradient errors is inconclusive.

**Combined: regression in mask positions.** Relative to BatchNorm alone, the final mask changed in 17 places. Of the 18 original CPU disagreements, 15 cleared and three remained: `(18 + 5 − 17) / 2 = 3` in common. Two previously correct positions became incorrect. The first mask corrected all four errors. All builds received the exact CPU gradient at the final ReLU and applied their own masks exactly. Changed positions account for 100% of the immediate squared gradient error (6.774% → 3.813% relative L2). This does not isolate a particular convolution patch.

All six combined convolutions requested L1 packing and reported FP32 partials, HiFi4 and FP32 accumulation. Pooling, scatter and 1×1 spatial BatchNorm were absent. Unprobed dispatches rose from 248 to 254; tracked peak live bytes stayed at 36,050,344 (36,836,776 with probes). The [decision table](stack-alignment.md#aligned-candidate-decisions) limits each recommendation to the paths tested.

### Aligned standard verification

See [shared backend verification](stack-alignment.md#shared-backend-verification) for the subsequent Crank integration and [backend ports](stack-alignment.md#backend-ports) for the three additional standard fixes. The measurements below predate both.

`e77e89f` promoted the first six files of the [aligned series](../patches/fixes/series.json) on aligned TT-XLA only. Build `d72190393a9d` uses TT-MLIR `ed855b9814c7` and TT-Metal `4dd50472774d`. With no optional patches, the four strict checks below passed on the same fixtures and all 28 tensors matched their individual candidates exactly. No timing, NoC or fallbacks.

| Check | Promoted → saved suite | Identical tensors | Peak / reserved host GiB |
|---|---|---:|---:|
| Two-layer statistics | `c736becd` → `2692352a` | 20 | 0.79 / 3 |
| ResNet-18 BatchNorm | `34d2f55e` → `db358752` | 4 | 0.79 / 5 |
| ResNet-18 max pool | `34d2f55e` → `54fb15d1` | 2 | 0.77 / 5 |
| Decoder upsampling | `34d2f55e` → `aec91d45` | 2 | 0.80 / 5 |

`c736becd` retried interrupted `82bf99a3` (no tensors, partial RSS). The additional singleton control in `34d2f55e` failed independently. The 8×8 block in `f6b82e9c` matched all 16 tensors and probes from `935f01b5`, including its strict gradient failures and 4 / 18 mask disagreements (**pre-existing mismatch**).

`8492937` added [reader sizing](../patches/fixes/conv-reader/README.md). The new TT-Metal `d4c7cb5e40e2` tree `8dd30603b11a` matches the reader-only candidate. Both narrow-width operator tests passed. Standard build `1d183383af3d`, no optional sets, passed the native 4×4 projection in `d9376b57`. Output and both gradients matched `a28c41ac` exactly. No fallbacks or timing; peak RSS 1.78/6 GiB.

The final block-count and singleton-mean combination (`e7cf8e7da24e`, build `9bb77f1f104d`) used TT-Metal tree `f0b2e57d3c08`. `db2538eb` matched all 19 projection and block tensors from `a5493785`; `d00adc71` matched all eight final BatchNorm tensors from `fde7f3a1`. No new or worsened failures. Peak host RSS was 1.79 and 0.87 GiB of 6 for the projection and block, and 0.82 GiB of 5 for both BatchNorm cases. No timing or fallbacks. The [block](#aligned-convolution-isolation) and [singleton](#aligned-singleton-batchnorm) strict mismatches remain excluded.

### Aligned singleton BatchNorm

`resnet18_final_batchnorm`, ResNet-18 `layer4.1.bn2`, 2×512×1×1. One cold native training step on aligned TT-XLA, Diagnostics level 0, BF16, HiFi4, FP32 accumulation, D2M off, seed 7, one worker. Fixture `a0e80a18be74`, no fallbacks. Both graphs used saved population statistics.

| Relative L2 vs CPU BF16 | Standard `34d2f55e` | `aligned-batch-mean` `b210b3bf` |
|---|---:|---:|
| Output | 4.066% fail | 0.274% pass |
| Weight gradient | 4.157% fail | 0.243% pass |
| Bias gradient | Exact | Exact |
| Input gradient | 49.594% fail | 0.374% fail |

**Pre-existing input-gradient mismatch.** The [independent check](../benchmarks/campaigns/alignment-mean.json) `9b7a682b` at `6f1297f` repeated the comparison on seed 19 with reader sizing standard. The campaign now runs only the promoted series. Both [elementwise comparisons](campaigns.md#elementwise-failure-changes) used identical eager tensors within each pair. Each resolved 22 of 28 input-gradient failures. All six remaining failures per fixture were present on the control, four with identical values. No new or worsened failures in any tensor. The strict failures remain excluded from ranking. The residual arithmetic discrepancy is unresolved.

| Seed · standard → mean | Output failures resolved | Weight failures resolved | Input gradient relative L2 | Max input gradient error | Parameter cosine | Host RSS GiB / reserved |
|---|---:|---:|---:|---:|---:|---:|
| 7 · `34d2f55e` → `b210b3bf` | 10 | 5 | 49.594% → 0.374% | 105 → 0.5625 | 0.999565 → 0.999999 | 0.83 → 0.80 / 5 |
| 19 · `f2a817e1` → `fde7f3a1` | 4 | 0 | 49.146% → 0.604% | 61.5 → 0.6875 | 0.999970 → 0.999999 | 0.81 → 0.82 / 5 |

Both singleton trials were untimed (85 → 84 dispatches, tracked peak 25,389,056 bytes). With seed 19 the spatial 2×2 control passed; all four tensors matched exactly, 85 calls and 25,407,488 peak bytes on both builds. Host RSS was 0.81 → 0.82 GiB of 5 reserved. No fallbacks. The same candidate build passed direct TT-NN midpoint, running-variance, aliased-buffer and BF16 inference regressions.

**Passing two-layer diagnostic:** `d1a86550` matched all 20 saved tensors from `c736becd` (0.79/3 GiB each). The [two-layer preset](../benchmarks/presets/alignment-batchnorm.json) with device timing compared standard `29aa6f30` (`1d183383af3d`) with `232c1366` (`22768f818890`, `aligned-batch-mean`). All 20 tensors matched exactly between builds. Both passed strict checks with zero fallbacks, parameter cosine and norm ratio 1. One cold 2×32×1×1 native training step, same precision and level as above: 472,925 → 449,935 device cycles (−4.86%), 157/157 → 155/155 calls timed, tracked peak 2,025,088 bytes unchanged, host RSS 0.97 → 0.93 GiB of 3 reserved. This measures the diagnostic only.

### Aligned convolution isolation

The [projection and block preset](../benchmarks/presets/alignment-convolution.json) used the promoted standard build, the same settings as the singleton check and [ReLU probes](campaigns.md#relu-probes) on the block only. Matched model, fixture and CPU reference hashes per layer. No timing or fallbacks.

- **Projection, 2×256×4×4:** Standard `f6b82e9c` reproduced the full network's 264-byte reader page against a 256-byte allocation in native backward. Both gradients are missing. Reader sizing alone (`a28c41ac`) preserved the output exactly and passed all strict checks. Weight and input gradient relative L2 were 0.268% and 0.521%; parameter cosine 0.999996, norm ratio 1.000000. Adding block counting (`a5493785`) matched all three tensors exactly. Peak host RSS was 1.03 (partial), 1.78 and 1.78 GiB respectively, each reserving 6 GiB.
- **Block, 2×64×8×8:** Reader + counting matched all 16 standard tensors including the incorrect gradients and both masks (**pre-existing mismatch**). The projection weight-gradient convolution used one input channel shard and eight output channel shards. Both layer controls had `packer_l1_acc=0`: the count cannot change `determine_packer_l1_acc` when disabled. The [operator regression](stack-alignment.md#fix-audit) covers the enabled case. These layers check the unaffected path.
- **FP32 packing alone** (`2c9a04eb`) changed the request from 0 to 1. All 16 block tensors matched the historical combined probe `f8ccff61` exactly. This setting alone reproduces the [two new mask errors](#aligned-resnet-18-block) (**regression**), despite lower relative errors on all seven gradients. Standard, reader + counting and packing alone used 253 dispatches, 36,836,776 tracked peak bytes and 0.87, 0.85 and 0.86 GiB host RSS respectively, each reserving 6 GiB.
- **Partial reloads after reader + counting** (`6edcaadd`, `cc1922e07eb1`): the projection passed. Output, weight and input gradient errors were 0.111%, 0.219% and 0.119%. Parameter cosine was 0.999998 and norm ratio 0.999996. All three projection and six block convolutions reported FP32 partials. Peak host RSS was 1.78 and 0.85 GiB of 6 each. **Block regression:** all seven strict gradient failures remained. Input-gradient error fell from 7.183% to 4.521%; parameter cosine rose to 0.998928. The first mask corrected all four errors. The second went from 18 to seven errors with 21 changed positions: two errors persisted and five were new. The final ReLU received the exact CPU gradient and applied its own mask exactly. The mask differences account for all immediate gradient error. Tracked peak and dispatch counts were unchanged on both workloads.

#### Recovered projection timing

[Campaign `c04be612`](../benchmarks/campaigns/alignment-projection-costs.json) at `10c4d76` predates reader promotion and the [FP32 retirements](../patches/archive/README.md). It used the same 4×4 projection, builds and settings as the cold checks with one warm-up and two measured native training steps. All strict CPU checks passed, all 36 dispatches per measured step were timed and no fallbacks occurred. Tracked peak was 548,551,076 bytes on every measured step; this can omit L1 scratch and circular buffers.

| Aligned candidate selection | Suite | Median device cycles | Peak / reserved host GiB |
|---|---|---:|---:|
| Reader sizing | `8d94030a` | 2,101,372.5 | 1.91 / 6 |
| Reader + block counting | `93016583` | 2,101,372.5 | 1.91 / 6 |
| Reader + block counting + partial reloads | `a93c691a` | 2,102,923 | 1.90 / 6 |

No speedup can be claimed against the failed standard control. Counting preserved both measured spans and all nine tensors across the three steps with packing off. Reloads added 1,550.5 cycles (+0.074%) relative to counting. The projection passed with the same errors as in the cold checks. The failing block remains excluded from timing and rankings.

#### Packed projection gradients

The [TT-NN regression](../patches/fixes/conv-blocks/tt-metal/03-test-projection-gradient.patch) checks both sides of the packing decision without the archived compiler override. It reproduces the stride-2, 1×1 projection and its input and weight gradient lowerings. It uses CPU autograd, two 4×4 images, BF16 small integers, HiFi4, FP32 accumulation and exact checks on Blackhole TT-Sim. The weight gradient swaps batch and channels and slices the top-left result of a dilated block-sharded convolution.

| Channels | Incorrect weight-gradient values, packing enabled: standard → counting | Packing disabled |
|---|---:|---|
| 128 → 256 | 25,488/32,768 → 0 | Exact on both |
| 256 → 512 | 102,406/131,072 → 0 | Exact on both |

Forward and input gradients were exact throughout. The candidate passed 4/4 cases and standard passed 2/4. The standard Metal source tree was `8dd30603b11a`; the isolated `a5493785` Metal tree `b7c7fd1a7ec6` adds only block counting and its operator test. Both ran the same new test in disposable overlays. No device timing or host reservations for these direct checks. Aligned TT-XLA leaves packing unset here; its [measured costs](#recovered-projection-timing) cover packing off only.

### Isolated residual guard

[Residual guard](../patches/fixes/residual-guard/README.md) [campaign `6919d40e`](../benchmarks/campaigns/residual-guard-validation.json) compared `331c3ca1` and `4b207fa0` under the standard confirmation conditions. Both residual campaigns now run only the standard stage. Use the [original snapshots](../patches/README.md#saved-selections) for the paired builds. All 17 successful captures passed with complete timing and zero fallbacks. Peak RSS was 8.26/9 GiB. Median inference device span in cycles:

| Input | Control, both builds | Level 1 standard → guard | Level 2 standard → guard |
|---|---:|---:|---:|
| 32×32 | 1,100,008 | 358,083 → 356,864 | Shard failure → 339,962 |
| 64×64 | 1,299,104 | 433,872 → 433,872 | 378,085 → 378,085 |
| 224×224 | 1,885,731 | 590,370 → 590,370 | 760,024 → 760,024 |

At 32×32 both guarded graphs kept the final residual adds and all 20 folds. Level 1 relative L2 rose from 1.131% to 1.158%. The failed level 2 control provides no speed comparison.

[Broader coverage `4a01ddf8`](../benchmarks/campaigns/residual-guard-coverage.json) matched inference tensors and cycles on tiny (47,348), residual (64,604) and encoder-decoder (58,098) CNNs, below 0.25% relative L2 with zero fallbacks. AlexNet inference and all five native training cases failed or stalled on both builds. Small CNNs exceeded 3 GiB reservations, reaching 4.08 GiB in training and 3.31 GiB in inference.

After TT-MLIR 04, `af62136e` compared standard `197fe174` with guard-only `dcc79f30`. Both passed 32×32 inference at level 1 (308,509 → 308,457 cycles) and reproduced the same five training failures: a grid overflow, three unaligned readbacks and an AlexNet SIGFPE. These cold one-step captures omitted NoC and are separate from the full-trace medians above.

### ResNet-18 correctness iteration cost

Reference TT-XLA Diagnostics, BF16, HiFi4/FP32, level 2, ResNet-18 64×64, batch two. Campaign `af62136e`, suite `909a1640`, build `dde6ad26`, residual and layout guards. One cold native step with cycle timing, no NoC, one worker. The capture took 1,321 s, including 487 s reported for compilation and 794 s for execution. Peak host RSS was 12.96/31.58 GiB. Gradient checks failed, so this is diagnostic evidence only.

`tt-profile analyse` attributed 42,723,527 of 55,366,579 cycles (77.2%) to layout operations. The 42 unattributed forward tilize-with-padding calls alone took 19,089,162 cycles. Events 1116 and 1127 expand BF16 512×512×3×3 weights from 4.5 MiB to a 512 MiB tiled shape. Forward IR also prepares compact 1×1×4608×512 convolution weights. The backward IR permutes the largest gradients back to 512×512×3×3. These costs are measured separately from the [inconclusive gradient experiment](../patches/archive/performance/p5-compact-gradients/README.md).

All 2,952 device calls had timing. Swap and memory pressure were recorded, so wall times describe this capture only. The 35,000 excluded mock calls are compiler work, not additional training steps. Level 2 searches sharded layouts. TT-MLIR caches stateless constraints but deliberately rechecks L1 capacity against live allocations. Mock counts alone cannot quantify the time saved by changing a pass. Use [quick checks](../benchmarks/README.md#quick-correctness-checks) to isolate a layer; whole-network confirmation remains necessary.

### Transpose layout checks

Aligned TT-XLA Performance, Blackhole TT-Sim v1.10.8, TT-MLIR `91feaf7ddd2b`, TT-Metal `0a90c1d67012`, BF16, HiFi4/FP32, seed 7, one worker and one cold native backward step without timing or NoC. Control `92222b8b` used snapshot `bb9c515c11c9` and build `131b803b7c18`. Combined `795bf888` used [three transpose fixes](../patches/fixes/README.md#aligned-transpose-fixes) in the order listed, snapshot `05780799295d`, series `483001d61409`, build `65c66941886a`. Model, fixture and eager hashes matched. No source changes or fallbacks.

All control outputs passed. Both MLPs failed on the two weight gradients, with passing biases and input gradients. Both weight matmuls used `transpose_a` and the block-sharded 2D multicast reader. The projection stopped in `get_cb_info` with missing `weights_dtype`. Neither weight nor input gradients were returned.

Parameter cosine / norm ratio against eager CPU BF16. Calls and tracked peak live bytes cover a complete step. RSS is peak host GiB (control → combined / reservation). The failed projection control has only partial RSS.

| Training layer | Control | Combined | Strict CPU | Calls | Peak bytes | RSS GiB |
|---|---|---|---|---:|---:|---:|
| Transformer MLP, 32×64, L2 | 0.645875 / 0.646288 | 0.999992 / 1.000406 | Pass | 53 → 54 | 212,992 unchanged | 0.80 → 0.78 / 5 |
| ViT MLP, 64×64, L2, initial guard | 0.520370 / 0.940485 | 0.702740 / 1.013667 | Pre-existing mismatch | 53 → 55 | 323,584 unchanged | 0.81 → 0.79 / 5 |
| ViT MLP, 64×64, L2, revised guard | 0.520370 / 0.940485 | 0.999993 / 1.000299 | Pass | 53 → 54 | 323,584 unchanged | 0.81 → 0.79 / 5 |
| ResNet-18 projection, batch 2, 2×2, L1 | Backward failed | 0.999998 / 1.000021 | Pass | — → 36 | — → 547,967,576 | 1.04 → 1.79 / 6 |

`tt-profile compare` found identical outputs, MLP biases and MLP input gradients. Transformer switched to interleaved A with a fused or explicit transpose. Its weight cosines rose from 0.495754 and 0.675334 to 0.999996 and 0.999990, clearing 9,461 elementwise failures. ViT's first weight rose from 0.385568 to 0.999996, clearing 7,585 failures. Its second weight remained bit-identical to control (cosine 0.533429, ratio 1.021463, 7,572 failures). No new or worsened errors. The initial guard covered 2D multicast only. ViT dispatch `1494016` selected 1D width sharding on a single 64×64 shard, which uses the same block reader.

**ViT correction.** `085c8084` reran only the failing layer after moving the guard into shared 1D/2D validation. The convolution patches were unchanged (snapshot `e91263c1a2dd`, series `3c87af5f4681`, build `b555294c34e2`). Both transposed matmuls used interleaved A (`1480704`, `1510400`); the two untransposed backward matmuls retained block sharding. Weight cosines were 0.999996 and 0.999991, norm ratios 1.000141 and 1.000398. All 15,157 control failures cleared with unchanged output, biases and input gradient. Same fixture and CPU reference, no fallbacks. Transformer and projection results above are from the initial build.

The projection compiled with BF16 weights and automatic sharding. Dispatch `65536` ran the width-sharded reader with 16 input cores, eight output cores and eight 32-channel weight blocks. The input gradient passed at cosine 0.999985 and norm ratio 1.000582. Both gradients were checked against CPU; the control returned neither. This verifies the two convolution changes together. No cycle comparison is available. Whole models were not run.

**Operator validation and [promotion](stack-alignment.md#transpose-fix-promotion).** On the `085c8084` build, 12/12 matmul, 4/4 weight dtype and 1/4 shard consistency cases passed initially. The three stride-two cases stopped before comparison: the test device had zero `L1_SMALL` bytes for halo configuration. With `config_tensors_in_dram=True`, as in the projection IR, all four shard cases passed exact CPU checks on the same binaries. Only the test fixture changed. Logs: `output/diagnostics/transpose-regressions.pn0dHJa9/{device,fixture}.log`. All three fixes are standard on the aligned backend.

### Sharded matmul readers

Aligned TT-XLA `382ae2e`, snapshot `8e6e06fd1db4`, build `4077b8c340cc`, TT-Metal `551474b75e15`, Blackhole TT-Sim 1.10.8. Whole-model control `b66af114` ran level 2, Performance mode, BF16, HiFi4/FP32, seed 7, one worker and one cold native training step without timing or NoC. The [multicast A fix](../patches/fixes/matmul-transpose-shards/README.md) was standard. Both forward and input gradients passed, with no fallbacks. Simple Transformer passed 18/18 parameter gradients. ViT passed 31/37; both `value.weight` and `norm1.weight` gradients, embedding weight and position failed strict relative L2. Dispatches `9554944` and `9736192` used transposed height-sharded A for the two attention value gradients.

Direct TT-NN checks on this build used tile-distinguishing BF16 values and one-hot inputs. All nine multi-tile failures occurred after exact input readback and passing interleaved and explicit-transpose controls. Each of the [three reader guards](../patches/fixes/README.md#aligned-transpose-fixes) targets one reader path. The two right-operand defects were found at operator level; all 2,249 transposed right operands in the 308 earlier traces reviewed were interleaved.

Combined experiment `4ebff851` (`2b2632a`, snapshot `903f22b4919d`, build `720d53966db2`, patch selection `71104856f048`) used identical profiles, base revisions, simulator, model, fixture and CPU hashes. `tt-profile analyse` confirmed HiFi4 and FP32 accumulation on 24/24 and 53/53 applicable calls. Both models passed strict output and input gradient checks with no fallbacks. No timing or NoC; cycle cost unknown.

| Native training · control → combined | Strict parameters | Parameter cosine | Norm ratio | Calls | Peak live bytes | Host RSS GiB / reserved |
|---|---:|---:|---:|---:|---:|---:|
| Simple Transformer 32×64 | 18/18 → 18/18 | 0.999965 → 0.999965 | 0.998683 → 0.998683 | 365 → 365 | 653,440 → 653,440 | 0.86 → 0.88 / 4 |
| ViT 32×32 | 31/37 → 37/37 | 0.999814 → 0.999982 | 0.996467 → 0.996650 | 698 → 698 | 1,845,248 → 1,845,248 | 1.06 → 1.08 / 4 |

`tt-profile compare` found all 20 Simple Transformer tensors identical. Its single-tile height-sharded A remained legal (`4350976`). ViT logits were identical. The six failing gradients changed from 4.16–5.30% to 0.75–1.10% relative L2 against CPU. Minimum parameter cosine was 0.999551. TTNN IR `%146` and `%317` use interleaved DRAM A. Dispatches `9549824` and `9731072` explicitly transpose A before ordinary matmuls `9550848` and `9732096`. Transposes rose 50 → 52, interleaved-to-sharded calls fell 41 → 39. All 19 transposed right operands remained interleaved.

**Promotion decision.** All 38 direct TT-NN tests passed on that private build, including 12 existing multicast A tests. Logs: `output/diagnostics/matmul-readers.GCwBeoTw/{control,operators}.log`. The guards are standard on aligned XLA and Crank only. No device timing or independent operator memory measurements. Additional layout changes can cost bandwidth and temporary storage.

| Guard | Control → combined | Scope and limitation | Decision |
|---|---|---|---|
| [Reuse A](../patches/fixes/matmul-reuse-transpose-a/README.md) | 5/8 → 8/8 | Split and local matrices; ViT recovers, tracked peak unchanged | Promote: rejects incorrect tile order, retains one-tile control |
| [Reuse B](../patches/fixes/matmul-reuse-transpose-b/README.md) | 5/8 → 8/8 | One or two batches; operator exposure only | Promote: rejects incorrect local tile order |
| [Multicast B](../patches/fixes/matmul-mcast-transpose-b/README.md) | 5/8 → 10/10 including two new single-tile cases | L1 1D/2D and DRAM 2D; operator exposure only | Promote: rejects unsafe width shards, keeps DRAM height shards |

### ResNet-18 projection

After TT-MLIR 04, campaign `f7aa8c36` repeated the 32×32 level 1 check. Standard `d3449027` and fusion `11129dc4` both passed inference at 856,890 cycles with identical tensors, no fallbacks and peak RSS ≤3.98/6 GiB. Both failed in backward on `ttnn.conv_transpose2d` (partial peaks 7.32/30.09 and 7.32/28.14 GiB).

The [projection diagnostic](../benchmarks/README.md#quick-correctness-checks) `dfe401da` reproduced the same missing `weights_dtype` on build `6c3c4335` in 28 s (partial RSS 1.03/6 GiB). The backward op uses a 1×1 kernel, stride two, 512 input and 256 output channels. TT-NN's `ConvT2DSliceAttr` holds the weight type separately, but `get_L1_usage` passes a configuration without it to buffer sizing.

Isolated `ttmlir-opt` validation with the captured Blackhole 13×10 descriptor and slow dispatch found a second issue. Supplying BF16 exposed eight output blocks versus 16 weight blocks under automatic sharding. Explicit height sharding with BF16 passed validation; height sharding alone failed. This checks compiler legality only. No device timing or gradient result.

The [quick CNN preset](../benchmarks/presets/cnn-quick.json) `056b4da0` used the same standard build. Residual CNN passed in 22 s (0.80/5 GiB). ResNet-18's first block completed in 48 s (0.88/6 GiB). Its parameter cosine was 0.999073 and norm ratio 0.998789, but all six parameter gradients and the input gradient exceeded the 4% relative L2 limit. Both captures had zero fallbacks. Times are host capture durations for different scopes.

### Native backward diagnostics

Aligned TT-XLA `702d8467` (`382ae2e`, same standard build as `b66af114`), Performance level 1, 32×32, batch two, seed 7, one cold native BF16 step, one worker. All 63 applicable dispatches used HiFi4/FP32. Forward and backward completed without fallbacks, 2,410 calls, peak RSS 7.65/30.91 GiB, untimed. Only `fc.bias.grad` passed out of 64 tensors. Forward cosine was 0.821778 (59.84% relative L2); parameter cosine 0.129481, norm ratio 0.986673, sign disagreement 41.91%, worst `bn1.bias.grad` −0.208293. Input gradient cosine was 0.119112. The forward linear uses interleaved B; neither backward matmul exercises the three additional readers. Five final BatchNorm calls reduce just two samples each (`2×512×1×1`). Sensitivity to BF16 rounding and subsequent ReLU mask changes is plausible; the one-step trace does not isolate the first divergence. Earlier `d3449027` lacks all gradients, so attribution is inconclusive.

Reference TT-XLA campaign `73db3593` passed ResNet-18 BF16 inference at 32, 64 and 224 pixels. Native training failed at all three sizes (parameter gradient cosine 0.06582, 0.87782 and 0.93183 respectively). At 224 the norm ratio was 1.00017 with zero fallbacks and 9,605/9,970 fully timed dispatches. Peak host RSS exceeded reservations in 64 and 224 inference (6.10/6 and 11.01/9 GiB) and 224 training (32.63/32.59 GiB).

[Layout safety `134a4dda`](../patches/fixes/layout-safety.md#validation) had three passes, three mismatches and one compile failure. [ReLU probes](../benchmarks/campaigns/relu-diagnostics.json) (`75d9a73b`) reproduced the gradient metrics. One cold BF16 step, seed 7, zero fallbacks, timing disabled. Every backward gate matched its own device mask.

| Last ReLU | Changed positions vs CPU | Incoming → outgoing gradient relative L2 | Squared error at changes |
|---|---:|---:|---:|
| ResNet-18 64×64 | 86/4096 | 0.096% → 16.72% | 99.997% |
| Tiny CNN 8×8 | 1/2048 | 0.112% → 4.52% | 99.95% |
| Encoder-decoder 32×32 | 4/8192 | 0.502% → 1.96% | 92.93% |
| Residual CNN 16×16 | 0/8192 | 0.438% → 0.448% | 0% |

Only residual CNN training and the ResNet-18 inference control passed. The probes locate amplification; the upstream source remains uncertain. Peak RSS was 9.64/27.50 GiB for ResNet-18 training and ≤1.01/5 GiB elsewhere.

- [Large filter `04a2a544`](../patches/archive/candidates/large-filter-gradient/README.md#validation-results): AlexNet native backward completed with no fallbacks, but gradient cosine was 0.81678 and norm ratio 0.81737. Both models missed a backward timing. The exact-shape rewrite was archived. The later [sliced convolution fixes](#sliced-convolution-verification) restored execution on the reference stack.
- [Forward precision `1be19d7b`](../patches/precision/training-forward/README.md#results): combined cast preservation and ordered sums matched all 17 ResNet-18 ReLU outputs. Parameter cosine rose from 0.89458 to 0.999892, but nine tensors failed strict checks. All three small CNNs passed. No fallbacks or device timings.

### Focused correctness checks

Workbench `eb640f3`, one worker, one untimed BF16 step, seed 7, HiFi4 with FP32 accumulation, strict CPU checks and no fallbacks.

**[BF16 rounding](../patches/fixes/bf16-roundtrip/README.md).** Reference TT-XLA Performance level 1, build `6c3c4335` → `8f39d6bb` (only the cast guard, series `4bfd7d09`). Model and fixture hashes matched within each pair. Both builds emitted the casts in TTIR. Only the guarded build retained them between add and subtract in TTNN. The diagnostic deliberately amplifies rounding differences.

| Mode · suites | Output relative L2 | Gain gradient relative L2 | Calls | Peak / reserved GiB |
|---|---|---|---|---|
| Inference `ea5b751f` → `55045d00` | 46.59% → 0 | — | 9 → 11 | 0.73 → 0.72 / 3 |
| Native training `3c0e87e8` → `32a818e4` | 46.59% → 0 | 53.38% → 0 | 18 → 22 | 0.74 → 0.73 / 3 |

Input gradients matched exactly on both builds. Gain gradient cosine rose from 0.89318 to 1 and norm ratio changed from 1.18086 to 1.

[Campaign `af62136e`](#resnet-18-correctness-iteration-cost) added only the cast guard to the residual and layout guards (`909a1640` → `a9141318`). ResNet-18 32×32 inference stayed at 308,457 cycles. At 64×64, one native training step returned identical values for all 64 tensors at 55,366,579 cycles. Both builds failed strict checks (parameter cosine 0.89458, norm ratio 0.98901, input gradient relative L2 49.04%). No fallbacks. Peak RSS was 12.96/31.58 and 12.64/31.37 GiB. Four captures were skipped on pause.

**[Reduction ownership](../patches/fixes/reduction-shards/README.md#alexnet-output-layer).** The routing fix restored the isolated AlexNet classifier bias gradient. Four multi-core reshape cases failed on both original builds. The additional [rank-one padding fix](../patches/fixes/reduction-shards/README.md#operator-validation) and expanded grid tests passed 27 reductions and six reshape checks on TT-Metal `b651e026`.

Neither diagnostic establishes whole-model correctness or a speedup. Device cost and convergence remain unknown for the [training precision patches](../patches/precision/README.md).

### Standard build verification: TT-MLIR 05 and 06

Workbench `21e9abc`, TT-MLIR `3ef204e5`, standard reference build `e8562be3`. Three one-worker Blackhole TT-Sim checks passed with no optional patches or CPU fallbacks. Each used one cold BF16 step at HiFi4/FP32 without device timing.

- ResNet-18 32×32 inference `3165ee38`, Diagnostics level 2 with native folding: 1.158% relative L2, max absolute error 0.015625. IR kept all eight residual adds and 20 convolutions. Peak host RSS 1.00/5 GiB.
- BF16 diagnostic `5998fe03` (inference) and `1ec43709` (native training), Performance level 1: exact outputs and gradients against CPU and the isolated candidate. Peak host RSS 0.72/3 GiB in each mode.

### Isolated layout guards

Workbench `53ae80d`, reference TT-XLA Diagnostics level 2, TT-MLIR `3ef204e5`, TT-Metal `3cb68579`. Each pair used standard build `e8562be3` and one guard, identical model and fixture hashes, seed 7, BF16, HiFi4, FP32 accumulation, one worker and one cold Blackhole TT-Sim step. No device timing or NoC. Both controls failed, so their memory peaks are partial and no speed or memory savings can be inferred. Both candidates passed without fallbacks.

| Candidate · build | Workload · control → candidate | Strict CPU checks | Peak RSS / reserved GiB |
|---|---|---|---|
| [matmul-tiles](../patches/fixes/matmul-tiles/README.md) · `35e7da76` | AlexNet 224×224 inference `7171440e` → `0dd96781` | SIGFPE before dispatch → output relative L2 0.312%, max absolute error 0.0001221 | 1.16 → 1.51 / 9 |
| [sharded-readback](../patches/fixes/sharded-readback/README.md) · `9661560a` | Residual CNN 16×16 native training `998a34bc` → `bb60dd6c` | 32×16 shard error → 4/4 tensors passed, parameter cosine 0.999993, norm ratio 0.999614 | 0.80 → 0.78 / 5 |

AlexNet retained five convolutions and three linear operations. All eight reported HiFi4 and FP32 accumulation. The crashed control's fallback count is unknown. Residual CNN backward IR moved the 32×1×16×16 BF16 operand from height-sharded L1 to interleaved DRAM before `to_layout` and `from_device`. Both weight gradients passed (relative L2 0.507% and 0.215%); input gradient relative L2 was 0.243%. All four backward compute calls reported HiFi4/FP32.

With only [shard-grid](../patches/fixes/shard-grid/README.md), 22/22 `TestOpModelLibMockDevice` tests passed. The test-only control threw on nine rows over eight. The patched compiler rejected that request and accepted the next legal layout. This mock has no workload memory or timing measurements. The [combined training failures](../patches/fixes/layout-safety.md#validation) remain unresolved.

**Standard TT-Metal 06:** Workbench `8184904`, TT-Metal `b651e026`, reference build `80562a02`. Both TT-NN regressions passed. AlexNet `446ed5ea` repeated the same untimed inference preset without optional patches or fallbacks. All 1,000 outputs matched `0dd96781` exactly. Peak host RSS was 1.49/9 GiB.

### Layout guards and gradient mismatches

Workbench `0864fd7`, Blackhole TT-Sim, reference TT-XLA Diagnostics level 2. One cold native step with all ReLU probes, seed 7, BF16, HiFi4, FP32 accumulation, one worker, strict CPU checks, no device timing or NoC. Standard `d1302edd` (build `80562a02`) failed during backward in all three cases. With one candidate at a time, all three completed without fallbacks but failed gradient checks. Model and fixture hashes matched within each comparison; all 13 available forward tensors matched the level 2 controls exactly.

| Workload | Control failure → candidate suite · build | Parameter cosine / norm ratio | Control → candidate RSS / reserved GiB |
|---|---|---|---|
| Tiny CNN 8×8 | 32×8 readback → `4b7fba5f` · `6f843fd2` | 0.999485 / 0.998609 | 0.77 → 0.79 / 5 |
| Encoder-decoder 32×32 | 32×16 readback → `4b7fba5f` · `6f843fd2` | 0.999875 / 0.999515 | 0.92 → 0.94 / 5 |
| ResNet-18 `layer3.0` 8×8 | Nine rows over eight → `810078db` · `3ed5eb83` | 0.998696 / 0.999839 | 1.46 → 2.06 / 8 |

**[Readback](../patches/fixes/sharded-readback/README.md).** The guard moved the affected operands to interleaved DRAM before untilizing. Standard level 1 `9ba2e663` already used interleaved DRAM. All 24 saved tensors matched exactly across levels, including every probe and gradient. Tiny CNN failed `conv1.weight.grad` and `x.grad` (4.65% and 4.28% relative L2). Both encoder weight gradients failed elementwise checks. The same ReLU mask differences were present before the level 2 control crashed, with the [previously observed amplification](#native-backward-diagnostics).

**[Grid](../patches/fixes/shard-grid/README.md).** The isolated `resnet18_transition` block reproduced the full graph's overflow. Its projection used an 8×8 grid and the main branch 9×8. The final ReLU's incoming gradient matched CPU exactly. Ten of 8,192 forward mask positions differed, accounting for all the 4.36% relative L2 error immediately after that gate. Both gates matched their own device masks. All nine parameter gradients and `x.grad` failed strict checks. Level 1 stopped at the [missing transpose-convolution weight dtype](#resnet-18-projection); no independent backward comparison is available.

Level 1 peak RSS was 0.77/5, 0.84/5 and 1.08/8 GiB respectively. Failed executions give partial memory peaks. These cross-level diagnostics establish neither a speedup nor a memory saving.

### Shard fix timing controls

Workbench `6dd7e20`, standard `80562a02`, Blackhole TT-Sim, TT-XLA Diagnostics, native BF16 training, HiFi4, FP32 accumulation, seed 7, one worker, one cold untimed step without probes. Standard level 2 `3081cef7` reproduced all three failures. Each isolated candidate passed strict CPU checks and matched **all gradients** from standard level 1 `100b6717` exactly. The convolution output differed by 0.115% relative L2 between levels; the other two outputs were identical. No fallbacks.

| Workload | Level 2 failure → candidate suite | Gradient cosine / norm ratio | Peak host GiB: L2 control / candidate / L1 |
|---|---|---|---|
| Residual CNN 16×16 | 32×16 readback → `d2ed8fdf` | 0.999993 / 0.999614 | 0.78 / 0.81 / 0.78 (5 reserved) |
| ResNet-18 `layer3.0.conv1` 8×8 | Nine rows over eight → `773d4f34` | 0.999997 / 0.999750 | 0.82 / 1.10 / 1.02 (8 reserved) |
| AlexNet classifier 4096 | Bias error 123.83% → zero `6ba0f44e` | 1 / 1 | 0.89 / 0.90 / 0.89 (29.90 / 29.61 / 29.92 reserved) |

The grid case isolates the 3×3 stride-2 convolution before BatchNorm and ReLU. Its 1152×256 weight-gradient result used a 9×8 grid. Weight and input gradient relative L2 were 0.228% and 0.286%. This leaves the [full block mismatch](#layout-guards-and-gradient-mismatches) open. Tiny MLP 128 passed level 2 on all four builds (0.77–0.79/3 GiB). Failed control peaks are partial. The original timing campaign used the same implementations with additional regression tests.

### Shard fix device costs

Campaign `d8bc51ea`, Workbench `7c6dac3`, same stack and settings as the [correctness checks](#shard-fix-timing-controls). One worker, one warm-up, three measured native training steps with device timing and no NoC. All ten captures passed strict CPU BF16 and gradient checks with no fallbacks, complete timing and verified HiFi4/FP32 dispatches. Model and fixture hashes matched within each pair. No source changes. The [current campaign](../benchmarks/campaigns/shard-costs.json) compares standard levels 1 and 2; use [saved selections](../patches/README.md#saved-selections) on the original revisions to reproduce the individual candidate builds.

**Affected paths:** standard level 1 `159b1f09` → level 2 with one candidate. Standard level 2 crashed or returned incorrect values on these workloads. The deltas include the compiler level change and cannot isolate patch overhead. Peak live memory covers [tracked pools](campaigns.md#measurement-limits).

| Workload · candidate suite / build | Median device-step cycles | Change | Calls/step | Peak live MiB | Peak host RSS / reserved GiB |
|---|---:|---:|---:|---:|---|
| Residual CNN 16×16 · readback `62fd53d4` / `9fad6ad4` | 198,049 → 202,601 | +2.30% | 64 → 68 | 8.80 → 10.43 | 3.29 → 3.32 / 5 |
| ResNet-18 `layer3.0.conv1` 8×8 · grid `ce03ccf0` / `46467149` | 709,391 → 736,448 | +3.81% | 36 → 36 | 137.36 → 195.15 | 3.52 → 3.62 / 8 |
| AlexNet classifier 4096 · reduction `59ddeebf` / `e76622d8` | 176,306 → 191,223 | +8.46% | 18 → 32 | 40.85 → 48.53 | 3.37/26.45 → 3.41/28.90 |

All parameter and input gradients matched level 1 exactly on every step. Parameter cosine / norm ratio against CPU were 0.999993 / 0.999614, 0.999997 / 0.999750 and 1 / 1 respectively. The 3×3 convolution output differed by 0.115% relative L2 across levels; the other outputs matched. These are independent diagnostics; no combined configuration was measured.

- **Readback:** the tiled 32×1×16×16 L1-to-DRAM copy before untilizing took 274, 274 and 272 cycles. On the first measured step, dispatch gaps increased from 77,013 to 81,714 cycles.
- **Grid:** the 1152×256 result used a 9×8 grid. On the first measured step, movement rose from 458 to 17,359 cycles and convolution from 15,838 to 24,768. Layout operations still accounted for 547,815 cycles.
- **Reduction:** the rank-one result stayed on the input's 32 cores and used the local writer. The first measured step added 14 memory conversions in TTNN IR. Two reduction calls took 700 → 657 cycles in total, while dispatch gaps rose from 19,024 to 34,537 cycles. This does not measure the separate cross-grid writer.

**Same-level control:** Tiny MLP 128 at level 2 used **173,076 cycles**, 61 calls and 0.80 MiB tracked peak on all four builds. Standard `13bdfdbe`, readback `1cfa444c`, grid `cad072c9` and reduction `beda22cd` had identical step ranges (173,052–173,083), parameter cosine 0.99999946 and norm ratio 1.000008. All exceeded the 3 GiB host reservation (3.30, 3.29, 3.29 and 3.29 GiB respectively). This control checks for collateral changes only.

### Combined shard promotion evidence

The reference build includes [TT-MLIR 07](../patches/fixes/sharded-readback/README.md), [TT-MLIR 08](../patches/fixes/shard-grid/README.md) and [TT-Metal 07](../patches/fixes/reduction-shards/README.md). [Promotion](../AGENTS.md#correctness-fix-promotion) covers readback, grid validation and reduction ownership with vector padding. The wider training limitations below remain open.

Reference TT-XLA Diagnostics level 2, `sharded-readback` → `shard-grid` → `reduction-shards`, series `59f6e80b9356`, build `898de1c40430`. Both suites used one worker, seed 7 and one cold native BF16 step at HiFi4/FP32 without timing or NoC. Model, fixture and CPU reference hashes matched the corresponding controls. Both suites had stable sources and zero fallbacks. The [device costs](#shard-fix-device-costs) are for individual candidates.

**Strict checks:** `716be1e3` (Workbench `3795f0a`) passed all four cases. Tiny MLP matched standard level 2 exactly. Residual CNN, the AlexNet classifier and the ResNet-18 stride-2 convolution matched their respective [isolated fixes](#shard-fix-timing-controls) exactly, including gradients. Peak host RSS / reserved GiB in that order: 0.77/3, 0.80/5, 0.89/29.94 and 1.09/8. The classifier check covers the affected layer. The later [sliced convolution checks](#sliced-convolution-verification) recovered whole AlexNet backward with remaining strict gradient failures. See [startup and convolution checks](#startup-and-convolution-candidate-checks) for the independent padding, halo and Tracy results.

**ReLU probes:** `771b49dc` (Workbench `c1f7f8b`) supersedes `a7ff43a7`, excluded because the source fingerprint changed. All three strict CPU checks failed. `tt-profile compare` found zero difference across all 43 outputs, gradients and probes versus the [individual guards](#layout-guards-and-gradient-mismatches).

| Workload | Exact vs isolated | Strict CPU result and attribution | Peak / reserved GiB |
|---|---|---|---|
| Tiny CNN 8×8 | 8/8 vs `4b7fba5f` | Pre-existing mismatch: all eight also match standard level 1 `9ba2e663` | 0.79/5 |
| Encoder-decoder 32×32 | 16/16 vs `4b7fba5f` | Pre-existing mismatch: all 16 also match `9ba2e663` | 0.94/5 |
| ResNet-18 `layer3.0` 8×8 | 19/19 vs `810078db` | Inconclusive for the full backward pass: all five forward tensors match `d1302edd`, which stopped before returning gradients | 2.05/8 |

The grid guard uses the same shape predicate as TT-Metal's `TensorSpec` constructor. The final ReLU's ten changed mask positions predate the guard and account for all of the 4.36% error immediately after that gate. In [historical forward precision checks](../patches/precision/training-forward/README.md#results), the same guard and 9×8 grid remained active while `layer3.0` went from 0/9 to 9/9 passing parameter gradients (`2ba53e83` → `50da01e5`). That experiment changed arithmetic and still failed nine gradients elsewhere. It cannot establish equivalence for the missing unpatched block gradients.
