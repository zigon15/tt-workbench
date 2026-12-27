# Optimisation overview

For ResNet-18 inference on Blackhole TT-Sim, start with **native Conv + BatchNorm
fusion** at level 1 for 32×32 and 224×224 and level 2 for 64×64.
At 32×32 the level 2 patched build uses the residual guard.
Keep BF16, HiFi4 and FP32 accumulation fixed when comparing runs.

## Native compiler optimisations

These [compiler settings](reference.md#compiler-settings) are available on the
standard build, which includes all [bootstrap correctness fixes](../patches/fixes/README.md).

| Technique | How it works | Status |
|---|---|---|
| Layout and sharding | `--optimization-level 2` searches L1 placements and removes redundant data movement. | At 32×32, level 2 with folding fails a 1×64 shard check. Level 1 with folding passes. Set `--math-fidelity hifi4 --fp32-acc` explicitly. |
| Conv + BatchNorm + ReLU | `--conv-multiply-fusion` folds fixed channel scales and offsets into convolution weights and biases. TT-MLIR can then fuse ReLU. | Off by default in TT-XLA. Matched custom P2 at 64×64 and 224×224. |
| Constant evaluation | `--const-eval --const-eval-cpu` precomputes fixed expressions for reuse. | On by default. Disabling evaluation timed out at 32×32 and 64×64. Moving evaluation to TT-Sim had a high warm-up cost at 64×64. |
| D2M elementwise fusion | `--d2m-fusion` groups compatible elementwise operations into generated kernels. | Both 64×64 trials failed with grid or coordinate errors. Use `--no-d2m-fusion` on this simulator. |
| Executor | `--no-aot-autograd` uses the forward compiler directly. `--lazy-execution` skips the legacy executor's internal sync. | Inference only in Workbench; lazy execution requires metadata mode. The profiler still synchronizes step boundaries. Routing tested; timings unavailable. |
| Constant inputs | `--no-const-eval-inputs-to-system-memory` disables TT-MLIR's post-hoisting input placement pass. | Requires constant evaluation. Timing and memory effects unmeasured. |
| Weight conversion | `--weight-dtype bfp_bf8` or `bfp_bf4` requests TT-MLIR conversion of eligible matmul and linear weights. | Separate precision groups. TT-NN tile restrictions apply. Accuracy and timings unverified. |

Use the [baseline sweep](profile-capture.md#find-the-fastest-unpatched-baseline)
to select a passing unpatched HiFi4 reference. Executor, input packing and
reduced-fidelity comparisons are separate experiments.

## Workbench optimisations

For [inference screens](profile-capture.md#screen-and-confirm-inference-variants),
Workbench enables TT-Metal device timing without `PROFILE_NOC_EVENTS`. Both
flags are native to the pinned stack. This changes instrumentation. Compare
shortlisted variants with full traces (up to six workers), then verify the
final pair with one worker before reporting gains.
For ResNet-18 64×64 BF16 inference with native level 2 fusion, all 74 calls
per measured step were timed in both modes. The screen (`7d9c3a80`, two
steps) recorded a median span of 209,074 cycles and 4.01 GiB peak worker
RSS. Full confirmation (`9a03bd44`, three steps) recorded 378,085 cycles
and 4.18 GiB. Both passed CPU checks without fallbacks. Different step
counts and NoC instrumentation preclude a speedup claim. The comparison
tables below use full traces.

[Cache validation](../benchmarks/campaigns/jit-cache-validation.json) (`9866ef32`,
64×64 BF16 ResNet-18 inference, level 2 native folding) found 0/300 JIT hits
on repeated temporary paths. Stable runtime paths yielded 300/300 on both
warm screens. With one worker, one warm-up and one measured step, capture
time fell from 72.00 s cold to 34.76 and 34.46 s warm at 209,085 cycles.
Six warmed full traces (one warm-up, three measured steps each) took 691 s
serially, 252 s with three workers and 246 s with six requested, five active.
All had 378,085 median cycles. All 25 captures passed CPU BF16 checks
(0.906% relative L2) without fallbacks. Peak RSS of 4.17 GiB supports the
[5 GiB folded reservation](profile-capture.md#profile-a-suite); six simultaneous
device captures under that reservation remain unmeasured.

For queued suites, [adaptive workers](profile-capture.md#adaptive-workers)
can increase concurrency after RAM stabilises. The scheduler samples memory
every second and considers prior peaks for matching captures. CPU smoke
testing and simulated admission tests passed. The TT-Sim throughput effect
is unmeasured; the timings above used static scheduling.

The [suite runner](profile-capture.md#test-optional-patches) applies
[candidate fixes](../patches/candidates/README.md),
[precision patches](../patches/precision/README.md) and
[performance experiments](../patches/performance/README.md) to an isolated
copy of the standard build. The suite shares the resulting patched build.

| Patch or control | What it changes | Evidence |
|---|---|---|
| `compiler-controls` | Exposes existing TT-NN double buffering and TT-MLIR activation fusion via `--conv-tuning both-buffers --eltwise-activation-fusion`. | At 64×64, buffering alone saved 34.2% of device span, activation fusion alone 2.9%, and both together 36.8% versus native fusion. Larger buffers use more local L1. |
| `residual-guard` | Candidate TT-MLIR correctness fix: keep dynamic 1×1 skip connections out of bias preparation. | Passed all nine ResNet-18 inference cases. Broader training failures block promotion; see below. |
| `layout-safety` | Candidate TT-NN matmul tile validation and TT-MLIR gradient readback and grid checks. | [Opt-in reproducers and diagnostics](../patches/candidates/layout-safety/README.md); three passes, three mismatches and one failure. |
| `large-filter-gradient` | Candidate TT-MLIR rewrite of the oversized AlexNet weight-gradient convolution. | [Compiler tests and TT-Sim compilation](../patches/candidates/large-filter-gradient/README.md#validation-results) passed. Gradients failed. |
| `bf16-roundtrip` | Candidate TT-MLIR fix preserving FP32 → BF16 → FP32 narrowing. | [Compiler regression passed](../patches/candidates/bf16-roundtrip/README.md) in the combined build. Independent validation pending. |
| `training-forward` | Optional TT-XLA precision patch for ordered FP32 convolution sums, BatchNorm statistics and residual rounding. | [Three CNN training passes with the cast guard](../patches/precision/training-forward/README.md#results); nine ResNet-18 tensors still fail. |
| `reduction-shards` | TT-NN height reduction checks width-shard ownership before using local writers. | [AlexNet bias reproducer](../patches/candidates/reduction-shards/README.md). Device validation pending. |
| `ordered-gradients` and `wide-forward` | Optional TT-MLIR and TT-XLA precision patches for native convolution reductions, classifier gradients and large images. | [Combined campaign](../benchmarks/campaigns/native-gradient-validation.json). CPU shape tests passed; device validation pending. |
| `p1-nhwc` | Runs pointwise operations on flattened channels-last rows to reduce layout conversions. | CPU checks only. |
| `p2-bn-fold` / `p3-activation-fusion` | P2 folds inference BatchNorm in TT-XLA. P3 enables binary activation fusion. | Prefer the native folding flag and the selectable `compiler-controls` option. |
| `p4-l1-residency` | Favours compatible sharded L1 edges across residual blocks. | No change at 64×64: 378,086 cycles with or without P4. |
| `p5-compact-gradients` | Transposes convolution weight gradients before restoring their 4D shape to avoid tile padding. | 64×64 native BF16 training: both runs failed gradient checks (cosine 0.878, norm ratio 1.015, no fallbacks). Control lacked 2 backward timings, P5 lacked 69. Speedup unavailable. |
| `p6-split-k` | Splits channel reductions for wide 1×1 feature maps across four batched products. | Passed at 32×32 but increased device span by 1.4% versus the control. |
| Activation reuse | `--conv-tuning reuse` requests reuse on height shards. | 224×224 passed but switched to block sharding. Reuse remained off and span rose 19.6% versus native fusion. |
| `phase4-controls` | Exposes per-layer grid scoring, blocking, full inner dimension with double buffering, readers, beam width and halo placement. | Experimental. Verify effective settings in traces. |
| `--nhwc-input` | Prepares channels-last images for the first convolution using the standard build. | Account for host packing separately. |

## Measured ResNet-18 inference

Median [device span](profile-analysis.md#runs-dashboard-and-history-chart) in
cycles, including dispatch gaps. Control is level 2 with Conv + scale and D2M
off. Combined adds double buffering and binary activation fusion to
native Conv/BatchNorm folding, with the residual guard at 32 and 224.

| RGB input | Control | Native fusion | Combined | Saved vs control | Saved vs native |
|---|---:|---:|---:|---:|---:|
| 32×32 | 1,099,942 | Shard error | 220,274.5 | 80.0% | — |
| 64×64 | 1,299,198.5 | 378,086 | 238,774.5 | 81.6% | 36.8% |
| 224×224 | 1,885,685 | 760,050 | 465,887 | 75.3% | 38.7% |

Batch 1, seed 7, NoC enabled, one worker, one warm-up and two measured steps.
All timed rows passed eager CPU BF16 checks with zero fallbacks. The combined
runs fused nine ReLUs into convolutions and eight into residual adds. These
fixtures use random weights and initially neutral BatchNorm statistics.

### Unpatched baseline sweep

Same BF16 inputs, instrumentation and step counts as above. Median full-step
device span in cycles; each control is the matched level 2 trial without folding.

| ResNet-18 input | Control | Fastest passing trial | Span | Saved | Max relative L2 |
|---|---:|---|---:|---:|---:|
| 32×32 (`bf786ecf`) | 1,099,942 | Level 1, native folding | 358,096 | 67.4% | 1.13% |
| 64×64 (`d0e1959d`) | 1,299,198.5 | Level 2, native folding, device constants | 378,084 | 70.9% | 0.91% |

Both passed CPU BF16 checks with zero fallbacks. At 32×32, the IR prepares
20 convolution biases and the 20 BatchNorm dispatches disappear. Six level 2
folding variants failed the shard check. At 64×64, device constants removed
the CPU module and repeated at 378,084 cycles (`d2883f2d`). CPU constants
gave 378,086 cycles with the same 74 dispatches per measured step. The
two-cycle difference is within the observed variation. The respective captures
took 697 s and 93 s including warm-up; use CPU constants for further tuning.

At 224×224 all eight screens passed (`6ed36642`). The device-constants
worker peaked at 8.11 GiB RSS. Full traces in `8632dd43` reached 19.00 GiB
with device constants and 8.06 GiB without folding, so those full traces
reserve 22 and 9 GiB respectively. Two full traces finished before cancellation
(`1bb6b929`, one worker, one warm-up, three measured steps): native level 1
at 590,370 cycles and level 2 without transpose/matmul fusion at 760,040.
Both passed CPU BF16 checks (max relative L2 below 0.70%) with zero fallbacks
and all 124 and 77 dispatches timed per step, respectively. The control and
device-constants confirmation are missing; no matched control gain is available.

### Standard build confirmation before guard validation

Campaign `5740e31c` was cancelled after the standard build confirmation
(`8632dd43`) and executor/precision screen. All ten confirmed ResNet-18
inference captures passed CPU BF16 checks without fallbacks. Batch 1,
seed 7, HiFi4, FP32 accumulation, full NoC, six requested workers, one
warm-up and three measured steps. Median device span in cycles:

| Input | Level 2 control | Fastest confirmed native folding | Span | Saved | Max relative L2 |
|---|---:|---|---:|---:|---:|
| 32×32 | 1,100,008 | Level 1 | 358,083 | 67.45% | 1.13% |
| 64×64 | 1,299,104 | Level 2 | 378,085 | 70.90% | 0.91% |
| 224×224 | 1,885,731 | Level 1 | 590,370 | 68.69% | 0.70% |

The initial screen (`3a1e3d27`) again failed all six 32×32 level 2
folding variants. Their full-trace measurements are unavailable.

### Isolated residual guard

Campaign `6919d40e`, suites `331c3ca1` and `4b207fa0`: same full-trace
settings as above. Median ResNet-18 inference device span in cycles:

| Input | Control, both builds | Level 1 standard → guard | Level 2 standard → guard |
|---|---:|---:|---:|
| 32×32 | 1,100,008 | 358,083 → 356,864 | Shard failure → 339,962 |
| 64×64 | 1,299,104 | 433,872 → 433,872 | 378,085 → 378,085 |
| 224×224 | 1,885,731 | 590,370 → 590,370 | 760,024 → 760,024 |

All 17 successful captures passed CPU BF16 checks without fallbacks and with
complete measured timing. At 32×32 both guarded graphs retained the two final
residual adds and all 20 BatchNorm folds. Relative L2 rose from 1.131% to
1.158% at level 1. The failing standard level 2 run has no speedup baseline.
The largest observed worker RSS was 8.26 GiB against 9 reserved.

Broader campaign `4a01ddf8` matched inference tensors and cycles on both
builds for tiny (47,348), residual (64,604) and encoder-decoder (58,098)
CNNs. No fallbacks; CPU BF16 relative L2 below 0.25%. AlexNet inference
and all five native training workloads failed or stalled after a crash on
both builds. Gradient quality and training speedups are unavailable.
Small CNNs exceeded 3 GiB reservations, reaching 4.08 GiB in backward.

### Combined correctness candidates

Campaign `134a4dda` combined both candidates for single-step BF16 full traces
without warm-up. ResNet-18 and AlexNet inference and residual CNN training
passed. ResNet-18 completed backward (parameter cosine 0.89458, norm ratio
0.98901). Its gradients and those of Tiny CNN and encoder-decoder CNN failed
strict tensor checks. ResNet-18 and encoder-decoder each missed one backward
timing. AlexNet backward failed convolution validation. No XLA fallbacks were
recorded. These diagnostic runs have no matched speedup baseline.
[Results and remaining issues](../patches/candidates/layout-safety/README.md#validation).

The 3 GiB reservation was too low for native training: Tiny CNN reached
3.70 GiB, residual CNN 3.78 GiB and encoder-decoder CNN 4.38 GiB in
`134a4dda`. Full inference in `4a01ddf8` also peaked at 3.28 GiB for
residual CNN and 3.31 GiB for encoder-decoder CNN across the two builds.
Workbench now [reserves](profile-capture.md#profile-a-suite) 5 GiB for
these training cases and 4 GiB for the two full inference cases. The
training measurements cover one step; longer runs may need more memory.

### Native backward diagnostics

In `134a4dda`, ResNet-18 `fc.bias.grad` passed but `fc.weight.grad` failed
elementwise checks (3.48% relative L2). Relative L2 reached 10.76% on the
last BatchNorm bias and 49.04% on the input. [ReLU diagnostics](../benchmarks/campaigns/relu-diagnostics.json)
`75d9a73b` reproduced the gradient metrics on the same models, fixtures and
patches. One BF16 step, seed 7, no warm-up, device timing or NoC; zero XLA
fallbacks. Every probed backward followed the device's own mask exactly.

| Model and last ReLU | Mask changes vs CPU | Incoming → outgoing gradient relative L2 | Squared error at changed positions | Parameter cosine / norm ratio |
|---|---:|---:|---:|---:|
| ResNet-18 64×64 `layer4.1.relu#2` | 86/4096 | 0.096% → 16.72% | 99.997% | 0.89458 / 0.98901 |
| Tiny CNN 8×8 `relu#1` | 1/2048 | 0.112% → 4.52% | 99.95% | 0.99948 / 0.99861 |
| Encoder-decoder 32×32 `encoder.3#1` | 4/8192 | 0.502% → 1.96% | 92.93% | 0.99988 / 0.99952 |
| Residual CNN 16×16 `relu#1` | 0/8192 | 0.438% → 0.448% | 0% | 0.99999 / 0.99961 |

Only residual CNN training and the ResNet-18 inference control passed.
The first ResNet-18 ReLU already differed at 10/131072 positions. The first
pre-activation to fail the general tolerances was `layer3.0.relu#2`.
These data locate amplification at the masks; they do not identify which
upstream operations produced the differences. Minimal capture peaks were
9.64/27.50 GiB for ResNet-18 training, 1.01/5 for its inference control and
0.78–0.93/5 for the small CNNs. Keep the full-trace reservations.

### Large filter validation

Campaign `04a2a544` completed AlexNet 224×224 native BF16 training with
the [large filter candidate](../patches/candidates/large-filter-gradient/README.md#validation-results).
The previous build failed to compile. No XLA fallbacks, but parameter cosine
was 0.81678 and norm ratio 0.81737. ResNet-18 gradient metrics were unchanged.
With 16,000 profiler programs each still missed one backward timing and
logged dropped markers. Training RSS peaked at 27.16 GiB, within the
27.90 GiB reservation. Avoid further buffer increases without reviewing RAM.

### Forward precision

In [campaign `1be19d7b`](../patches/precision/training-forward/README.md#results),
the original `training-forward` set included the BF16 cast guard. With both,
all 17 ResNet-18 ReLU outputs matched CPU BF16 exactly. Input gradient
relative L2 fell from 49.04% to 1.74%, and aggregate parameter cosine rose
from 0.89458 to 0.999892 (norm ratio 1.000857). Nine parameter tensors
still failed elementwise checks. All three small CNNs passed native
training. No XLA fallbacks, no timing, no memory overruns. Concurrent
training in another worktree coincided with host swap and pressure.

## Next checks

Use the [native gradient campaign](../benchmarks/campaigns/native-gradient-validation.json)
to isolate the AlexNet reduction and BF16 cast guard, then measure the cost
and accuracy of the optional precision patches against matched controls.
Preserve native backward and strict checks.
Validate trained weights and physical hardware. Repeat the [stock compiler
search](profile-capture.md#search-compiler-settings) after stack upgrades,
especially for D2M and small residuals. Track training separately: its batch
statistics change with the input, so static inference folding does not apply.
