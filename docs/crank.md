# TT-Crank on Blackhole TT-Sim

TT-Crank registers a `tt` PyTorch device and lowers operations directly to TTIR. Workbench runs it in an isolated worker. The host still generates the eager CPU reference and reads the results in Trace Explorer.

## Build and run

Crank builds a PyTorch 2.10 extension in `output/stacks/crank/` using the [aligned backend](stack-alignment.md#configurations). The host reference uses PyTorch 2.11. Workbench verifies patched trees and loaded libraries against the build record. Smoke checks Blackhole mapping, BF16 addition and CPU fallback detection. See [prerequisites](setup.md) and [shared backend checks](stack-alignment.md#shared-backend-verification).

```sh
uv sync --locked
uv run tt-profile build crank
uv run tt-profile smoke --frontend crank
uv run tt-profile run tiny_mlp --purpose verification --backend ttsim --frontend crank --steps 1
```

## Choose execution

| `--execution` | Behaviour |
|---|---|
| `eager` (default for Crank) | Call the model directly. PyTorch dispatches individual operations; Crank can compile and cache each one. No automatic fusion across separate calls. |
| `regional` | Allow Dynamo graph breaks with `fullgraph=False`. The compiler can optimize each captured region. Missing compiler lowerings can still fail the run. |
| `compiled` | Require a full Dynamo graph with `fullgraph=True`. |

Both compiled paths specialise to input shapes. They default to level 0 and accept `--optimization-level 0`, `1` or `2` (**Compiler → Optimization level** in Trace Explorer). Eager has no graph-level selector. For Full benchmarks use `--crank-optimization-level` with `--crank-execution compiled` or `regional` so XLA settings stay independent.

Crank accepts BF16 inference and native backward with minimal, device timing or full NoC capture. Levels 1 and 2 request HiFi4/FP32 explicitly. Workbench verifies [native options](optimisations.md#native-crank-optimisation-levels) per graph and records them with the IR. TT-XLA flags do not apply. Suites run serially because Crank writes directly to the final binary cache path.

The native initializer resets the runtime path. The worker mounts the [mock descriptor and BRISC profiler source](setup.md#compatibility) read-only at the paths Crank actually uses. Named memory pools require Tracy allocation events and a successful `tracy-memory` export.

### Exercise a graph break

[Dynamic MLP](../models/README.md) branches on `.item()` before ReLU. With `--execution regional`, Python between regions contributes host time without a graph node. Regional training `f461f466` passed gradient checks without fallbacks. All 27 dispatches had timing and NoC data but lacked verified source links. `TEST_CRANK=1` enables device integration tests in `projects/profiler/tests/test_frontends.py`.

## Interpret a capture

- Eager captures save ATen calls in `graphs/{phase}_{step}.json`. Explicit markers identify dispatches inside a call. Missing module or source evidence, particularly in backward, can leave a dispatch unresolved. The ATen row groups dispatches within each step and phase. `calls` and `width` count dispatches, including repeats. `op_path.csv` and `op_path[]` retain hidden rows for the selected events.
- Compiled runs save FX and AOT graphs, the Crank artifact index under `graphs/crank/`, available TTIR and TT-NN files under `graphs/irs/` and Dynamo break reasons in `traces/graph_breaks.json`. Use `tt-profile compilation ID --json` for graph requests, cache hits and compile seconds. Graph capture alone does not establish device kernel fusion.
- A blocked CPU fallback stops the worker. Inspect `traces/fallbacks.json` and the worker log. Missing telemetry is unknown. Crank's blocking `.cpu()` readback is part of host timing, as is eager dispatch instrumentation. Compare like execution modes on the same stack.
- The existing backward workload checks forward output and gradients for fixed inputs and weights. It does not update parameters. Operator support, including training BatchNorm, is limited on this experimental frontend.

### Candidate fixes

`tt-profile suite --purpose experiment --frontend crank --execution compiled --candidate SET` selects a private build keyed by the standard receipt and ordered patch hashes. Crank accepts [compatible optional sets](../patches/README.md#frontend-compatibility) for TT-MLIR and TT-Metal, including shared backend changes. Podman mounts the selected tree read-only at the original paths. [Replay](../patches/README.md#saved-selections) retains the patch bytes. Automatic TT-XLA cache trimming excludes Crank.

## Compiled operator checks

The [lowering preset](../benchmarks/presets/crank-lowerings.json) covers the [original frontend blockers](model-correctness.md#tt-crank-results). At level 0, `1cb83490` recovered pooling and GELU backward but rounded fractional indices and returned a rank-one BatchNorm counter. `af279aea` truncated before casting and restored `tensor<i64>` before AOT writeback. Decoder output and input gradient then matched CPU exactly and all four BatchNorm tensors passed. The separate singleton test still exposed a rounding error.

### Candidate decisions

These eight fixes are standard. Cast truncation and BF16 rounding affect shared TT-MLIR; the other six affect Crank. Costs below are risks or layer measurements. The blocked controls cannot establish speedups.

| Fix | Evidence and scope | Cost and memory risk |
|---|---|---|
| [Spatial indexing](../patches/fixes/crank-spatial-index/README.md) | Exact gather and repeated-update gradients, including negative indices. Static suffix only. | Moderate: broadcast indices and scatter buffers |
| [Cast truncation](../patches/fixes/crank-cast-truncation/README.md) | Signed halves and TTIR-to-Linalg FileCheck pass. Exact decoder with spatial indexing. | Low: host floor, ceil and select temporaries |
| [Pool indices](../patches/fixes/crank-pool-indices/README.md) | Ties, overlap, value-only controls and isolated layer pass. Requires spatial indexing. | Moderate: saved indices, permutations and scatter |
| [Scalar results](../patches/fixes/crank-scalar-results/README.md) | Counter writeback and vector control pass. | Low: possible reshape |
| [Convolution backward](../patches/fixes/crank-conv-backward/README.md) | Four exact gradient cases and three small CNN comparisons. Ungrouped, unit dilation. | Moderate: permutations and filter intermediates |
| [erf](../patches/fixes/crank-erf/README.md) | Both direct derivatives and all 59 Transformer and ViT tensors pass. | Low: unary dispatch and output |
| [BF16 rounding](../patches/fixes/bf16-roundtrip/README.md) | Both dialect checks pass. Fixes 15 singleton errors and restores the rounded value in forward. | Moderate: 5–7 more calls, 1–8 KiB more peak storage per layer |
| [Training BatchNorm](../patches/fixes/crank-batch-norm/README.md) | Both updates, 12 isolated tensors and 80 local checks pass. Whole-model direction still fails. | High: FP32 reductions and temporaries, 91–93 calls per layer |

### BatchNorm saved statistics

TTIR can fold consecutive casts when `conservative_folding` is false. TTNN has an independent cast rewrite. Both must preserve FP32 → BF16 → FP32. The lossless reverse pair can fold.

| Stage | Value subtracted from the input |
|---|---|
| TTIR | `%5` after `mean → bf16 → f32` |
| TTNN without guard | `%10`, the original FP32 mean |
| TTNN with guard | `%12`, after narrowing `%10` to BF16 and widening again |

Adding the [rounding guard](../patches/fixes/bf16-roundtrip/README.md) alone (`c30ebd48` → `1e63fb2b`) resolved six output and nine input-gradient errors. All 12 tensors passed; singleton input-gradient maximum error fell from 4.125 to 4.77×10⁻⁷. All 18 direct tests passed.

## Native training integration

Compiled level 0, one cold BF16 step, seed 7, no timing. Before the BatchNorm revision, `42b91d40` returned native gradients for all seven models blocked in `98a88675`, without fallbacks. All 16 small CNN tensors matched aligned XLA `c556bd88` exactly. AlexNet input and convolution gradients matched `077d3928` exactly with no new or worse elementwise errors. ResNet-18 differed from XLA `118cd5b6`.

| Model | CPU checks | Parameter cosine / norm ratio | Calls | Peak live bytes | Host RSS GiB / reserved |
|---|---|---:|---:|---:|---:|
| Tiny CNN | 2/4 strict; pre-existing mismatch | 0.999480 / 0.998818 | 57 | 8,822,944 | 0.57 / 5 |
| Residual CNN | 3/4 strict; pre-existing mismatch | 0.999860 / 0.999847 | 82 | 9,115,504 | 0.57 / 5 |
| Encoder-decoder | 2/8 strict; pre-existing mismatch | 0.999659 / 0.999166 | 161 | 6,974,332 | 0.60 / 5 |
| Simple Transformer | Pass | 0.999983 / 0.998851 | 202 | 421,888 | 0.56 / 4 |
| ViT | Pass | 0.999989 / 0.999331 | 390 | 1,538,048 | 0.57 / 4 |
| AlexNet 224×224 | 3/18 strict; pre-existing direction failure | 0.993492 / 1.003835 | 357 | 1,333,474,340 | 2.62 / 31.57 |
| ResNet-18 64×64 | 1/64 strict; direction failure, attribution inconclusive | 0.810273 / 1.051562 | 2,468 | 5,894,367,348 | 7.27 / 31.57 |

### ResNet-18 isolation

ResNet-18 64×64, batch two. The revised BatchNorm changes saved statistics. The combined build also preserves BF16 rounding.

| Measurement | Initial `42b91d40` | Revised BN `0702a167` | Both `8434e53a` |
|---|---:|---:|---:|
| Strict tensors passing | 1/64 | 1/64 | 1/64 |
| Output relative L2 | 0.057439 | 0.056567 | 0.056938 |
| Parameter cosine / norm ratio | 0.810273 / 1.051562 | 0.804208 / 1.073430 | 0.806842 / 1.036621 |
| Weakest cosine, `layer1.1.bn2.bias.grad` | 0.726402 | 0.750637 | 0.674820 |
| Calls / tracked peak bytes | 2,468 / 5,894,367,348 | 2,504 / 5,797,557,364 | 2,604 / 5,797,572,724 |
| Host RSS GiB / reserved | 7.27 / 31.57 | 7.18 / 31.03 | 7.17 / 31.89 |

The last two columns have byte-identical forward and backward TTIR. Without the guard, TTNN saves a rounded inverse standard deviation but multiplies the weight by the unrounded `%92`. With the guard it uses `%96` after the round trip. The guard improves the aggregate norm ratio, but 11 new elements of the weakest gradient fail, three recover and 27 persistent failures worsen. Device timing was off.

For the initial and combined `conv1.weight.grad`, `tt-profile compare` found 456 new failing elements, 415 resolved and 4,279 worsened. The revised gradients also differ from XLA `118cd5b6` (cross-frontend cosine 0.833380). This fails the no-worsening requirement for attributing the result to a known issue.

### Local BatchNorm and ReLU checks

With both [probe patterns](campaigns.md#batchnorm-probes) set to `*`, `fc756227` reproduced all 64 tensors from `8434e53a`. Replay recovered the report; the original suite retains its failed report status. CPU replay with device inputs and incoming gradients passed 80/80 local checks. Outputs and parameter gradients matched exactly; maximum input-gradient error was 0.00000763.

The largest local input-gradient relative L2 was 3.20×10⁻⁷ or less. The first convolution already differed from CPU at the input to `bn1` (relative L2 0.368%, max 0.0078125). `bn1` returned the exact CPU answer for that input. The first ReLU had 54 different mask positions in 131,072. All 17 ReLUs applied their own masks exactly. At the last ReLU, 124 of 4,096 positions differed. Gradient relative L2 across this gate rose from 0.096% to 21.51%, with 99.998% of the immediate squared error at the changed positions. At `layer1.1.bn2`, incoming gradient relative L2 was already 63.55%. Its bias gradient matched the CPU reduction of that gradient exactly.

## Level 2 scatter and compiler queries

The [regression preset](../benchmarks/presets/crank-level2-regressions.json) covers isolated upsampling, encoder-decoder and Tiny MLP. `37b39c8b` versus `90e56508` and [Tune](model-correctness.md#direct-frontend-comparison) `f85c4f53`: one compiled BF16 training step, HiFi4/FP32, seed 7, one worker, no timing, fallbacks or graph breaks. [Offline checks](../tests/test_crank_level2.py) verify both promoted trees.

**Scatter.** The unpatched isolated layer and full decoder used the same row-major scatter writer (`6587469777259945603`). Its 1,024-byte logical rows overlapped when the optimiser divided them across eight 128-byte pages. Both patched graphs retain L1 block sharding, with one full-width 32×256 shard instead of eight 32×32 shards (dispatches `871424` and `9265152`). The full graph still tilises and converts through interleaved DRAM before returning to eight cores. Forward TTNN and backward TTIR are byte-identical to the Crank control. The [15 direct cases](../patches/fixes/crank-scatter-row/README.md#validation) also cover the BF16 reduction writer and legal full-row layouts.

`tt-profile compare` found all 7,619 isolated input-gradient failures resolved. Against the broken Crank control, the full model resolved 9,524 failing elements, introduced 12 and worsened five. The output and both decoder gradients were unchanged. All eight corrected tensors are **exactly equal** to aligned XLA `f325d96a`, including all 147 elementwise discrepancies against CPU. Four encoder gradients and `x.grad` retain strict failures; the weakest parameter cosine is 0.998390, input cosine 0.998828 and parameter sign disagreement fell from 46.76% to 0.57%. All six Tiny MLP tensors match the Crank control.

**Mock attribution and compute settings.** The worker now logs mock mesh initialisation. The reader identified meshes 2–9 from lifecycle messages and kept their events in `reports/mock_dispatches.json`. The encoder-decoder transposed-convolution query previously supplied no compute configuration (`9140224`), unlike execution (`9330688`). The corrected query `9132032` and execution `9322496` both specify HiFi4, precise math and FP32 accumulation. All nine execution convolution records agree. Older traces without the lifecycle markers remain ambiguous.

| Workload | Unfiltered control records | Execution + mock, combined | Tracked peak bytes on both | Host RSS GiB, control → combined / reserved |
|---|---:|---:|---:|---:|
| Upsampling | 107 | 66 + 41 | 1,214,464 | 0.57 → 0.57 / 5 |
| Encoder-decoder | 335 | 192 + 143 | 11,353,740 | 0.65 → 0.64 / 5 |
| Tiny MLP | 54 | 30 + 24 | 395,264 | 0.57 → 0.56 / 3 |

Mock filtering changes attribution only. These counts establish no dispatch saving. See [mesh logging](../patches/fixes/crank-mock-mesh/README.md) and [transpose query configuration](../patches/fixes/crank-transpose-compute/README.md).
