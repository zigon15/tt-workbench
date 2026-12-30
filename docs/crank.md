# TT-Crank on Blackhole TT-Sim

TT-Crank registers a `tt` PyTorch device and lowers operations directly to
TTIR. Workbench runs it in an isolated worker. The host still generates the
eager CPU reference and reads the results in Trace Explorer.

## Build and run

Use Linux x86-64, Python 3.12, uv, Git, rootless Podman, CMake, Ninja and a
host C++ toolchain. The initial build downloads the TT-MLIR CI image, source
dependencies, a CPU PyTorch wheel and the Blackhole simulator. Allow room
for a full TT-Metal and TT-MLIR build. Run from the repository root:

```sh
uv sync --locked
uv run tt-profile build crank
uv run tt-profile smoke --frontend crank
uv run tt-profile run tiny_mlp --purpose verification --backend ttsim --frontend crank --steps 1
uv run tt-explorer-ui
```

`build crank` uses the [shared lock](../revisions.aligned.lock) and the
TT-MLIR and TT-Metal entries of the [aligned series](../patches/fixes/series.json).
The TT-XLA wheel adapter stays with XLA. Bootstrap checks the upstream pins,
submodules and patch hashes before compiling in `output/stacks/crank/`.
The build container defaults to two CPUs and 10 GiB (`JOBS` and
`CRANK_BUILD_MEMORY`). Crank uses PyTorch 2.10 and TT-Sim v1.10.8; the host
CPU reference uses the workspace's PyTorch 2.11. The run records both versions.

Each successful build records the ordered patch hashes, deterministic commits,
trees, image, requirements and library hashes. Before launching a worker,
Workbench reconstructs the expected trees offline and checks the build record.
Dirty checkouts, local replacement commits and stale artifacts block execution.
Rebuild after updating the shared series. Older snapshots retain their own
source locks and require the corresponding installation for exact replay.

Smoke checks the simulator mapping, Blackhole architecture and a BF16
addition with strict CPU fallback detection. The first check also builds
matching Tracy 0.14.1 host tools. The standard TT-XLA checkout, Python
environment, firmware overlays and Tracy tools stay separate.
See [shared backend verification](stack-alignment.md#shared-backend-verification)
for the strict output and gradient comparisons.

## Choose execution

In **New run**, choose **TT-Sim → TT-Crank**. For a single experiment clear
**Select multiple models**. The same `frontend` and `execution` fields are
available in `ProfileRequest`, presets, suites and campaigns.

| `--execution` | Behaviour |
|---|---|
| `eager` (default for Crank) | Call the model directly. PyTorch dispatches individual operations; Crank can compile and cache each one. No automatic fusion across separate calls. |
| `regional` | Allow Dynamo graph breaks with `fullgraph=False`. The compiler can optimize each captured region. Missing compiler lowerings can still fail the run. |
| `compiled` | Require a full Dynamo graph with `fullgraph=True`. |

Both compiled paths specialise to input shapes. They default to level 0
and accept `--optimization-level 0`, `1` or `2` (**Compiler → Optimization
level** in Trace Explorer). Eager has no graph-level selector. For Full
benchmarks use `--crank-optimization-level` with `--crank-execution compiled`
or `regional` so XLA settings stay independent.

Levels 1 and 2 request HiFi4 and FP32 accumulation explicitly. Workbench
checks each graph's native options, saves them with the IR and mounts the
verified [Blackhole mock descriptor](setup.md#compatibility) read-only.
See [level verification](optimisations.md#native-crank-optimisation-levels)
and [standard model coverage](model-correctness.md#tt-crank-results).
Crank currently accepts BF16, inference or
native backward and minimal, device timing or full NoC capture. The native
initializer resets the runtime path; the worker mounts the verified BRISC
profiler source read-only at the path used for JIT compilation. This keeps
the checkout unchanged and prevents early host completion on slow dispatch.
TT-XLA compiler options are unavailable. Named memory pools require
matching Tracy allocation events and a successful `tracy-memory` export.
Suites use one worker because Crank writes cached binaries directly. Use
one TT frontend per suite or campaign.

### Candidate fixes

`tt-profile suite --purpose experiment --frontend crank --candidate SET` and Trace Explorer's
**Optional patches** tab accept `crank-` candidate sets targeting `tt-mlir`
or `tt-metal`. Crank's Python frontend and native bindings live in `tt-mlir`.
Use `--execution compiled` to test graph lowering. Keep the verified
standard build as the control. One private copy under
`output/stacks/crank/cache/performance/` serves the suite. The cache key
includes the standard receipt and ordered patch hashes. Podman mounts the
copy at the original build paths. Smoke and workers use the selected tree
read-only. Replay retains the archived patch bytes. Crank copies are
outside automatic TT-XLA cache trimming.

The [operator preset](../benchmarks/presets/crank-lowerings.json) exercises the
five [original blockers](model-correctness.md#tt-crank-results). All five
paths now have standard fixes.

```sh
uv run tt-profile suite --purpose verification --experiment --config benchmarks/presets/crank-lowerings.json --no-patches
```

### Compiled operator checks

Blackhole TT-Sim v1.10.8, aligned TT-MLIR `1781b252eafd`, TT-Metal
`d30a3538c186`. One cold BF16 step with native backward at level 0,
seed 7, one worker, no timing or NoC. Control `98a88675` (build
`2e13c18afb1d`) reproduced all five [original blockers](model-correctness.md#tt-crank-results)
after the shared backend update. Peak RSS ≤0.56 GiB within 4–5 GiB
reservations, partial because the controls stopped early.

`1cb83490` (snapshot `31857f1f98f6`, build `a2ca8ab82e27`) used the five
initial candidates, without scalar result restoration or cast truncation.
Model, fixture and CPU hashes matched within pairs. All reached the
previously missing operations. Two exposed additional issues.

| Native training | Strict result | Calls | Tracked peak bytes |
|---|---|---:|---:|
| Simple Transformer 64 | Pass, 18/18 parameters; cosine 0.999983, norm ratio 0.998851 | 202 | 421,888 |
| ResNet-18 max-pool 16×16 | Pass, exact output, input cosine 0.999999 | 35 | 3,720,608 |
| Tiny CNN 8×8 | Pre-existing mismatch, all four tensors identical to level 0 XLA `c556bd88` | 57 | 8,822,944 |
| Decoder upsampling 8×8 | Wrong coordinates: output cosine 0.593232 and input gradient cosine 0.568724 | 39 | 512,000 |
| ResNet-18 BatchNorm 8×8 | AOT counter writeback failed: `[1]` instead of `[]` | — | — |

Forward outputs of Tiny CNN and Simple Transformer matched the available
controls exactly. Neither control returned gradients. The four completed
captures reported zero fallbacks. Peak host RSS ≤0.60 GiB within 4–5 GiB
reservations. Failed controls give no speed baseline. The direct Crank
tests passed eight cases, including exact convolution gradients, repeated
integer indices and tied maxima. Both BatchNorm sizes failed writeback.

`af279aea` (snapshot `3e02a5028a81`, build `c69957bfc4c6`) added cast
truncation and scalar rank restoration. All three checks passed without
fallbacks. Peak host RSS was at most 0.59 GiB within 3–5 GiB reservations.

| Check | Strict result | Calls | Tracked peak bytes |
|---|---|---:|---:|
| Decoder upsampling | Exact output and input gradient; 3,271 and 1,835 failing elements resolved | 39 | 512,000 |
| ResNet-18 BatchNorm | All four tensors pass; parameter cosine 0.999998, norm ratio 1.000099 | 84 | 4,757,504 |
| Encoder-decoder inference 32×32 | Output cosine 0.999979, identical to XLA level 0 | 33 | 812,896 |

LLVM IR now truncates fractional coordinates before the rounding cast.
BatchNorm forward TTIR restores the counter to `tensor<i64>` before
AOT writes back the updated buffers. Neither correction changes strict
limits or the reference fixture.

Direct tests on `c69957bfc4c6` passed 17/18 cases including the six
upstream controls. The singleton BatchNorm input gradient failed at
one of 64 elements. Replaying the original expression on CPU reproduced
the same error (maximum 0.163086 at `[1,31,0,0]`), with cosine 0.503806
and norm ratio 0.02437. Differentiating the unrounded FP32 expression
lost the effect of BF16 saved statistics. The [training fix](../patches/fixes/crank-batch-norm/README.md)
preserves those boundaries and uses ATen's backward.

### BatchNorm saved statistics

Both the eager and AOT [host regressions](../tests/test_crank_batch_norm.py)
passed two updates at 1×1 and 8×8. On TT-Sim, `c30ebd48` (snapshot
`02e8d68a373d`, build `7b803d3a2ea5`) used the revised arithmetic.
The 32-channel singleton test passed the first update but missed one
input-gradient element by 0.4375 on the second. The 512-channel 1×1
layer failed strict output and input-gradient checks despite input
cosine 0.999643 and norm ratio 1.003065. Both parameter gradients passed.
The 2×2 and 8×8 controls passed all tensors. Peak host RSS ≤0.61 GiB
within 5 GiB, no fallbacks.

The singleton forward graph shows where rounding disappeared:

| Stage | Value subtracted from the input |
|---|---|
| TTIR | `%5` after `mean → bf16 → f32` |
| TTNN without guard | `%10`, the original FP32 mean |
| TTNN with guard | `%12`, after narrowing `%10` to BF16 and widening again |

TTIR allows consecutive casts to fold when `conservative_folding` is
false. TTNN also has a separate consecutive-cast rewrite. The layout
conversion guard does not apply to either case. The
[rounding fix](../patches/fixes/bf16-roundtrip/README.md)
uses the same guard as reference XLA in both dialects. On `7b803d3a2ea5`,
`ttmlir-opt --canonicalize` returned the original input in both narrowing
tests. On `9d8688011452`, FileCheck confirmed that both pairs survive
and the reverse, lossless TTIR pair still folds.

`1e63fb2b` (snapshot `30ca06b33a5e`, build `9d8688011452`) added only
that guard to `c30ebd48`. All 12 tensors passed. Eleven matched CPU
exactly; singleton input-gradient maximum error fell from 4.125 to
4.77×10⁻⁷. `tt-profile compare` found six output and nine input-gradient
failures resolved, none new or persistent. Fixture and CPU hashes matched,
no fallbacks, peak host RSS ≤0.62 GiB within 5 GiB per capture.

| BF16 training, batch two | Strict tensors, before → after | Calls | Tracked peak bytes |
|---|---:|---:|---:|
| 512 channels, 1×1 | 2 → 4 | 86 → 93 | 29,773,824 → 29,782,016 |
| 512 channels, 2×2 | 4 → 4 | 86 → 91 | 29,773,824 → 29,782,016 |
| 64 channels, 8×8 | 4 → 4 | 86 → 91 | 3,746,816 → 3,747,840 |

The final private build passed all 18 direct tests: 12 candidate cases,
three upstream indexing controls, two value-only pool controls and
inference BatchNorm. Both 32-channel BatchNorm sizes passed two updates,
including running buffers and the scalar counter.

### Native training integration

`42b91d40` exercised all seven previously blocked models on the same
`c69957bfc4c6` build as `af279aea`, before the BatchNorm revision.
All seven returned native gradients, with no fallbacks. The controls
`d317cfad` predate the [shared backend promotion](stack-alignment.md#layout-and-filter-promotion).
Use `98a88675` for the matched first failures. All captures were untimed.

| Model | CPU checks | Parameter cosine / norm ratio | Calls | Peak live bytes | Host RSS GiB / reserved |
|---|---|---:|---:|---:|---:|
| Tiny CNN | 2/4 strict; pre-existing mismatch | 0.999480 / 0.998818 | 57 | 8,822,944 | 0.57 / 5 |
| Residual CNN | 3/4 strict; pre-existing mismatch | 0.999860 / 0.999847 | 82 | 9,115,504 | 0.57 / 5 |
| Encoder-decoder | 2/8 strict; pre-existing mismatch | 0.999659 / 0.999166 | 161 | 6,974,332 | 0.60 / 5 |
| Simple Transformer | Pass | 0.999983 / 0.998851 | 202 | 421,888 | 0.56 / 4 |
| ViT | Pass | 0.999989 / 0.999331 | 390 | 1,538,048 | 0.57 / 4 |
| AlexNet 224×224 | 3/18 strict; pre-existing direction failure | 0.993492 / 1.003835 | 357 | 1,333,474,340 | 2.62 / 31.57 |
| ResNet-18 64×64 | 1/64 strict; direction failure, attribution inconclusive | 0.810273 / 1.051562 | 2,468 | 5,894,367,348 | 7.27 / 31.57 |

`tt-profile compare` found all 16 small CNN tensors identical to level 0
XLA `c556bd88`. ViT forward matched the original Crank control exactly.
Backward TTIR contains one `erf` in Simple Transformer and two in ViT.
AlexNet emitted three indexed pools and three sum scatters. All 18
AlexNet tensors agreed within tolerance with XLA level 0 `077d3928`,
including exact input and convolution gradients. All 15 elementwise
failures were unchanged, with none new or worse. The weakest weight
cosine against CPU was 0.914961 in the first filter. ResNet-18 used
indexed pooling and seven transposed convolutions. Its output and
gradients differed from XLA `118cd5b6`; matching overall trends alone
cannot establish a pre-existing mismatch.

### ResNet-18 isolation

`0702a167` (snapshot `04b22ff974eb`, build `fbe75c338888`) isolated the
revised BatchNorm without the rounding guard. Its TT-MLIR tree matches
`c30ebd48`. `8434e53a` used both changes (`9d8688011452`). Both repeated
ResNet-18 64×64 only. Same model, fixture and CPU hashes as `42b91d40`,
20 forward `rsqrt` operations, HiFi4 and FP32 accumulation on all 63
applicable dispatches, no fallbacks. The combined revision
**regressed gradient direction** against `42b91d40` despite the isolated
layer passes.

| Measurement | Initial `42b91d40` | Revised BN `0702a167` | Both `8434e53a` |
|---|---:|---:|---:|
| Strict tensors passing | 1/64 | 1/64 | 1/64 |
| Output relative L2 | 0.057439 | 0.056567 | 0.056938 |
| Parameter cosine / norm ratio | 0.810273 / 1.051562 | 0.804208 / 1.073430 | 0.806842 / 1.036621 |
| Weakest cosine, `layer1.1.bn2.bias.grad` | 0.726402 | 0.750637 | 0.674820 |
| Calls / tracked peak bytes | 2,468 / 5,894,367,348 | 2,504 / 5,797,557,364 | 2,604 / 5,797,572,724 |
| Host RSS GiB / reserved | 7.27 / 31.57 | 7.18 / 31.03 | 7.17 / 31.89 |

The last two columns have byte-identical forward and backward TTIR.
Without the guard, TTNN saves a rounded inverse standard deviation but
multiplies the weight by the unrounded `%92`. With the guard it uses
`%96` after the round trip. The guard improves the aggregate norm ratio,
but 11 new elements of the weakest gradient fail, three recover and
27 persistent failures worsen. Device timing was off.

For the initial and combined `conv1.weight.grad`, `tt-profile compare`
found 456 new failing
elements, 415 resolved and 4,279 worsened. The revised gradients also
differ from XLA `118cd5b6` (cross-frontend cosine 0.833380). This fails
the no-worsening requirement for attributing the result to a known issue.

### Local BatchNorm and ReLU checks

`fc756227` (snapshot `faa18d618695`, build `01910a123e9f`) used the
promoted base plus `crank-bf16-roundtrip` and `crank-batch-norm`. It
reproduced the TT-MLIR tree `efe40b0a8d18` and TT-Metal tree `08b68be55901`
of `8434e53a`. Same level 0, seed 7, 64×64, batch two, one untimed
native BF16 step and one worker. Both [probe patterns](campaigns.md#batchnorm-probes)
were `*`. No graph breaks or fallbacks. `tt-profile compare --model-only`
confirmed **all 64 model tensors were identical** to the unprobed run,
including the weak gradients. The CPU model tensor hash matched too.

Replaying each layer on CPU with the **device input and incoming gradient**
separates local arithmetic from accumulated model error. All 80 strict
checks passed, including the shortcut projections.

| Local tensor | Exact / total | Maximum absolute error |
|---|---:|---:|
| Output | 20/20 | 0 |
| Weight gradient | 20/20 | 0 |
| Bias gradient | 20/20 | 0 |
| Input gradient | 14/20 | 0.00000763 |

The largest local input-gradient relative L2 was 3.20×10⁻⁷ or less.
The first convolution already differed from CPU at the input to `bn1`
(relative L2 0.368%, max 0.0078125). `bn1` returned the exact CPU answer
for that input. The first ReLU had 54 different mask positions in
131,072. All 17 ReLUs applied their own masks exactly. At the last ReLU,
124 of 4,096 positions differed. Gradient relative L2 across this gate
rose from 0.096% to 21.51%, with 99.998% of the immediate squared error
at the changed positions. At `layer1.1.bn2`, incoming gradient relative
L2 was already 63.55%. Its bias gradient matched the CPU reduction of
that gradient exactly.

This explains why the layer checks can pass while whole-model gradient
direction fails. It does not establish the cause of every changed mask,
training convergence or a whole-model pass. The [regression](#resnet-18-isolation)
remains excluded from rankings.

**Report recovery.** The worker completed and saved both phases. The
original report mistook `graphs/batchnorm.json` for a graph index.
`tt-profile replay` recovered the report after correcting the reader.
The suite retains its failed report status. The diagnostic recorded
2,608 calls, 5,876,478,068 tracked peak bytes and peak host RSS
7.23/31.41 GiB. These costs include instrumentation.

### Candidate decisions

The eight original fixes are standard on the aligned series. Validation covers compiled
Crank level 0. Calls and peak bytes above describe the combined builds. Risk
estimates below cover unmeasured device cost; none of the failed standard
controls supplies a timing baseline.

Six fixes touch only `tt-crank/`. Cast truncation and BF16 rounding
change shared TT-MLIR code. FileCheck covers both rewrites.
The [offline promotion test](../tests/test_crank_stack.py) verifies both
archived selection hashes. The first eight fixes produced TT-MLIR tree
`efe40b0a8d18`, identical to `8434e53a` and `fc756227`.
The earlier six-fix build `de2d173b2db7` passed the addition smoke test.

| Fix | Evidence and scope | Cost and memory risk | Decision |
|---|---|---|---|
| [Spatial indexing](../patches/fixes/crank-spatial-index/README.md) | Exact gather and repeated-update gradients, including negative indices. Static suffix only. | Moderate: broadcast indices and scatter buffers | Promoted |
| [Cast truncation](../patches/fixes/crank-cast-truncation/README.md) | Signed halves and TTIR-to-Linalg FileCheck pass. Exact decoder with spatial indexing. | Low: host floor, ceil and select temporaries | Promoted |
| [Pool indices](../patches/fixes/crank-pool-indices/README.md) | Ties, overlap, value-only controls and isolated layer pass. Requires spatial indexing. | Moderate: saved indices, permutations and scatter | Promoted |
| [Scalar results](../patches/fixes/crank-scalar-results/README.md) | Counter writeback and vector control pass. | Low: possible reshape | Promoted |
| [Convolution backward](../patches/fixes/crank-conv-backward/README.md) | Four exact gradient cases and three small CNN comparisons. Ungrouped, unit dilation. | Moderate: permutations and filter intermediates | Promoted |
| [erf](../patches/fixes/crank-erf/README.md) | Both direct derivatives and all 59 Transformer and ViT tensors pass. | Low: unary dispatch and output | Promoted |
| [BF16 rounding](../patches/fixes/bf16-roundtrip/README.md) | Both dialect checks pass. Fixes 15 singleton errors and restores the rounded value in forward. | Moderate: 5–7 more calls, 1–8 KiB more peak storage per layer | Promoted for FP32 → BF16 → FP32 |
| [Training BatchNorm](../patches/fixes/crank-batch-norm/README.md) | Both updates, 12 isolated tensors and 80 local checks pass. Whole-model direction still fails. | High: FP32 reductions and temporaries, 91–93 calls per layer | Promoted for compiled training BatchNorm |

### Level 2 scatter and compiler queries

**Three standard fixes.** The control used Crank build `aaadb66265fa` on
Blackhole TT-Sim v1.10.8, aligned TT-MLIR `fd287bf7f279`, TT-Metal
`d30a3538c186`. The [Tune controls](model-correctness.md#direct-frontend-comparison)
are `f85c4f53` (Crank) and `f325d96a` (XLA) in the runs store. Experiment
`90e56508` (snapshot `0e5667076490`) adds a matching isolated upsampling
control at 16×16. One compiled native BF16 training step per input,
level 2, HiFi4, FP32 accumulation, seed 7, one worker, no warm-up,
device timing or NoC.

Experiment `37b39c8b` used snapshot `9e87b4c9450d` at `84b91e5`, series
`98aa47007c23`, private build `43a39291203a`, TT-MLIR tree
`3e6b7a2929a7` and TT-Metal tree `d9849616e763`. Model, fixture and
CPU hashes matched within pairs. No source changes, fallbacks or graph
breaks. The [offline tests](../tests/test_crank_level2.py) verify that
the aligned standard series produces both tested source trees. Set
`TT_CRANK_LEVEL2_SUITE` to the saved suite directory to check the
original archive and trace evidence. For a new standard-build check:

```sh
uv run tt-profile suite --purpose verification --no-patches \
  --config benchmarks/presets/crank-level2-regressions.json
```

| Workload | Strict CPU, control → combined | Gradient cosine / norm ratio, control → combined | Classification |
|---|---:|---|---|
| Upsampling 16×16 | 1/2 → 2/2 | Input 0.011048 / 0.709844 → 1 / 1 | Pass |
| Encoder-decoder 32×32 | 3/8 → 3/8 | Parameters 0.465792 / 0.868625 → 0.999659 / 0.999914 | Pre-existing mismatch against independent XLA control |
| Tiny MLP 128 | 6/6 → 6/6 | Parameters 0.999999 / 1.000113 unchanged | Pass |

**Scatter.** The unpatched isolated layer and full decoder used the
same row-major scatter writer (`6587469777259945603`). Its 1,024-byte
logical rows overlapped when the optimiser divided them across eight
128-byte pages. Both patched graphs retain L1 block sharding, with
one full-width 32×256 shard instead of eight 32×32 shards
(dispatches `871424` and `9265152`). The full graph still tilises and
converts through interleaved DRAM before returning to eight cores.
Forward TTNN and backward TTIR are byte-identical to the Crank control.
The [15 direct cases](../patches/fixes/crank-scatter-row/README.md#validation)
also cover the BF16 reduction writer and legal full-row layouts.

`tt-profile compare` found all 7,619 isolated input-gradient failures
resolved. Against the broken Crank control, the full model resolved
9,524 failing elements, introduced 12 and worsened five. The output
and both decoder gradients were unchanged. All eight corrected tensors
are **exactly equal** to aligned XLA `f325d96a`, including all 147
elementwise discrepancies against CPU. Four encoder gradients and
`x.grad` retain strict failures; the weakest parameter cosine is
0.998390, input cosine 0.998828 and parameter sign disagreement fell
from 46.76% to 0.57%. All six Tiny MLP tensors match the Crank control.

**Mock attribution and compute settings.** The worker now logs mock
mesh initialisation. The reader identified meshes 2–9 from lifecycle
messages and kept their events in `reports/mock_dispatches.json`.
The encoder-decoder transposed-convolution query previously supplied
no compute configuration (`9140224`), unlike execution (`9330688`).
The corrected query `9132032` and execution `9322496` both specify
HiFi4, precise math and FP32 accumulation. All nine execution convolution
records agree. Older traces without the lifecycle markers remain ambiguous.

| Workload | Unfiltered control records | Execution + mock, combined | Tracked peak bytes on both | Host RSS GiB, control → combined / reserved |
|---|---:|---:|---:|---:|
| Upsampling | 107 | 66 + 41 | 1,214,464 | 0.57 → 0.57 / 5 |
| Encoder-decoder | 335 | 192 + 143 | 11,353,740 | 0.65 → 0.64 / 5 |
| Tiny MLP | 54 | 30 + 24 | 395,264 | 0.57 → 0.56 / 3 |

The change in reported calls is an accounting correction. The control
includes planning activity, so a dispatch saving cannot be inferred.
Tracked peaks are recorded values; cycles and individual patch costs
are unmeasured.

| Fix | Evidence and scope | Cost and limitation | Decision |
|---|---|---|---|
| [Scatter row guard](../patches/fixes/crank-scatter-row/README.md) | Exact isolated gradients, full-model agreement with XLA and direct layout checks | Moderate risk: concentrated L1 writes, possible extra conversions on other shapes | Promoted for split-row validation |
| [Mock mesh logging](../patches/fixes/crank-mock-mesh/README.md) | 208 planning records isolated; explicit filters preserved | Low risk: extra host logs; no retroactive inference | Promoted for profiled Crank TT-Sim |
| [Transpose compute configuration](../patches/fixes/crank-transpose-compute/README.md) | Backward constraint query agrees with execution | Layout and L1 effects elsewhere unknown; no runtime estimate benchmark | Promoted for matching compiler settings |

### Exercise a graph break

`dynamic_mlp` reads an input mean with `.item()` and chooses whether to
negate the hidden tensor before ReLU. It is a single-run diagnostic outside the benchmark
suite. Compare regional capture against the eager CPU reference:

```sh
uv run tt-profile run dynamic_mlp --purpose diagnostic --backend cpu --execution regional --steps 1
uv run tt-profile run dynamic_mlp --purpose diagnostic --backend ttsim --frontend crank --execution regional --steps 1
```

CPU regional capture uses the existing FX/AOT graph recorder. Python code
between regions contributes to host time but has no graph node. To run
the opt-in simulator integration tests after building the stack:

```sh
TEST_CRANK=1 uv run pytest projects/profiler/tests/test_frontends.py -k device_capture
```

## Interpret a capture

- Eager captures save ATen calls in `graphs/{phase}_{step}.json`. Explicit
  markers identify dispatches inside a call. Missing module or source
  evidence, particularly in backward, can leave a dispatch unresolved.
  The ATen row groups dispatches within each step and phase. `calls` and
  `width` count dispatches, including repeats. `op_path.csv` and `op_path[]`
  retain hidden rows for the selected events.
- Compiled runs save FX and AOT graphs, the Crank artifact index under
  `graphs/crank/`, available TTIR and TT-NN files under `graphs/irs/` and
  Dynamo break reasons in `traces/graph_breaks.json`. Use `tt-profile
  compilation ID --json` for graph requests, cache hits and compile seconds.
  Graph capture alone does not establish device kernel fusion.
- A blocked CPU fallback stops the worker. Inspect `traces/fallbacks.json`
  and the worker log. Missing telemetry is unknown. Crank's blocking `.cpu()`
  readback is part of host timing, as is eager dispatch instrumentation.
  Compare like execution modes on the same stack.
- The existing backward workload checks forward output and gradients for
  fixed inputs and weights. It does not update parameters. Operator support,
  including training BatchNorm, is limited on this experimental frontend.

Omitting `--frontend` keeps CPU graph recording and TT-XLA full-graph
execution unchanged. Existing format 1 and 2 runs remain readable offline.
