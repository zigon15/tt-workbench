# Model correctness · Blackhole TT-Sim

## Scope

The [campaigns](../benchmarks/README.md#campaigns) check the eight
[benchmark models](../models/README.md#workloads) at their default sizes
in evaluation mode and with native backward. Additional ResNet-18 checks
cover 32, 64 and 224 pixels at TT-XLA level 1. Each capture uses seed 7,
one cold BF16 step, no device timing or NoC, and the original strict CPU
limits. Training uses fixed weights; these checks cannot establish
convergence or performance.

TT-XLA uses the aligned stack, Performance executor, HiFi4 and FP32
accumulation. TT-Crank uses compiled full graphs with level 0 explicitly
passed to its backend. Crank does not accept the XLA precision overrides.
Compare each frontend against eager CPU independently.

The [strict check and gradient rating](campaigns.md#numerical-checks)
answer different questions. The strict check covers every returned tensor.
Direction and magnitude use the concatenated parameter gradients, the
worst individual parameter and a separate check of the input gradient.
Missing gradients cannot qualify. A likely rounding discrepancy still
counts as a strict failure.

## Reproduction

Campaign definitions and coverage tests: `f666810`. Standard builds:
`134bcef`, clean snapshot `9f8ebd896239`, no optional patches. The
TT-XLA campaign `a76102df` uses build `40f15703f4c6` and a shared queue
of up to four workers. Level 0: `c556bd88`; level 1: `4288398c`;
level 2 inference: `42f8f88b`; level 2 training: `c256a61c`; extra
ResNet-18 sizes: `763f9c74`.
AlexNet and ResNet-18 training run exclusively. The two reused suites
below each used one worker. Use the experiment store for campaigns and
`4ebff851`, and the runs store for `702d8467` and `b66af114`.

## Sharded matmul verification

The [matched level 2 checks](optimisations.md#sharded-matmul-readers)
cover both Transformer training cells. On `4ebff851` all 59 tensors
passed against CPU, including six previously failing ViT gradients.
Simple Transformer matched its control exactly. The guards reject
unsafe layouts; direct callers must select legal alternatives.

All 38 TT-NN regressions passed, including nine previously failing
cases and the 12 original multicast A cases. The standard TT-Metal
tree `a363ddba4f99` and TT-MLIR tree `b7cf47dbe56d` match the combined
experiment. [Decisions and limitations](optimisations.md#sharded-matmul-readers)
distinguish the two operator-only checks from the ViT model path.

## Aligned TT-XLA execution failures

22 of 24 default-size inference checks passed with zero fallbacks.
Every model passed at level 0. The minimum output cosine across the
passing cells was 0.999961 (ResNet-18, level 0).

- **AlexNet inference, levels 1 and 2, and training, level 1** (`4288398c`, `42f8f88b`):
  SIGFPE during compilation. The classifier's three products have a
  single output row. Level 0 pads it to one full tile in interleaved
  DRAM. The aligned TT-NN `create_simple_matmul_program_config` still
  clamps both per-core counts
  to the available tile counts and divides by them (`matmul_program_config.cpp`
  lines 1156–1161). A speculative row-major layout could give zero rows
  of tiles. The reference [empty-tile failure](../patches/fixes/matmul-tiles/README.md) is a
  plausible explanation. The Python traceback does not identify a native
  instruction, so attribution remains open.
- **Tiny CNN, Residual CNN and encoder-decoder training, level 2** (`c256a61c`):
  all forward outputs passed. All input and parameter gradients are missing.
  TTNN IR retains height sharding in L1 when converting tiled tensors to
  row-major for readback. Tiny CNN `%32` → `%33` uses a 32×8 shard;
  Residual CNN `%25` → `%26` and encoder-decoder `%88` → `%89` and
  `%115` → `%116` use 32×16 shards. The first two native backtraces
  identify `ttnn::to_layout`; all three fail the physical tile alignment
  assertion. Level 1 Tiny CNN uses interleaved DRAM. The aligned `TTNNDecomposeLayouts`
  checks padding when tilizing. The reference [readback guard](../patches/fixes/sharded-readback/README.md)
  also handles the reverse direction.
- **ResNet-18 224×224 training, level 1** (`763f9c74`): backward
  compilation failed after a passing forward output. TTIR `%867` computes
  `conv1.weight.grad` using a batch of three, a 112×112 filter, dilation
  two and 7×7 output. TTNN `%915` requires 103,040 circular-buffer pages
  against a 65,535-page limit. No gradients returned. This is a device
  buffer limit; host RSS was 4.00/30.26 GiB before the error.

## Small CNN gradients

All six level 0 and 1 training checks passed forward and provisional
gradient quality with no fallbacks. Each failed strict CPU gradient checks.
Model, fixture and CPU hashes matched across levels. Values below are
parameter cosine / norm ratio, then the lowest individual parameter cosine.

| Model | Level 0 | Level 1 | Strict mismatches |
|---|---|---|---|
| Tiny CNN | 0.999480 / 0.998818, 0.998913 | 0.999480 / 0.998818, 0.998913 | First convolution weight and input |
| Residual CNN | 0.999860 / 0.999847, 0.999734 | 0.999979 / 1.000016, 0.999973 | First convolution weight |
| Encoder-decoder | 0.999659 / 0.999166, 0.998413 | 0.999659 / 0.999914, 0.998390 | Both encoder weights and biases, input; decoder weight at level 0 only |

`tt-profile compare` found identical Tiny CNN tensors. Moving from 0
to 1 resolved 478 Residual CNN weight elements and introduced three;
encoder-decoder gained three failures in the second encoder weight and
resolved one decoder weight element. Input gradient cosine stayed above
0.99882. Individual gradient norm ratios ranged from 0.98226 to 1.00072.
The [earlier ReLU probes](optimisations.md#native-backward-diagnostics)
support a rounding explanation for Tiny CNN and encoder-decoder. These
captures lack probes, so precise attribution remains open.

## Layout candidate decisions

All five original failing cases completed on the [combined build](optimisations.md#aligned-layout-recovery).
Neither guard changes arithmetic. Results are untimed and the original
failures prevent valid before/after cycle comparisons.

| Candidate | Evidence | Cost and limits | Recommendation |
|---|---|---|---|
| `aligned-matmul-tiles` | Incomplete M and N direct controls crashed; both now reject cleanly. Both AlexNet inference levels pass. | Host validation; Tiny MLP calls and memory unchanged. Invalid row-major inputs require a legal alternative. | **Promote** for program selection. |
| `aligned-sharded-readback` | Three backward crashes resolved. All gradients and outputs exactly match level 1, including strict failures. Five compiler regressions pass. | One or two DRAM copies per affected model. Timing and incremental memory unknown. Only unaligned height-sharded host readback. | **Promote** for readback. |

## ResNet-18 resolution checks

Inference passed at 32, 64 and 224 pixels at level 1 (cosines 0.999947,
0.999971 and 0.999990). At 64 pixels, levels 0 and 2 also passed.

| Level 1 training | Output cosine | Parameter cosine | Norm ratio | Opposite signs | Input cosine |
|---|---:|---:|---:|---:|---:|
| 32×32 `702d8467` | 0.821778 | 0.129481 | 0.986673 | 41.91% | 0.119112 |
| 64×64 `4288398c` | 0.998944 | 0.850769 | 0.994964 | 11.37% | 0.823741 |
| 224×224 `763f9c74` | 0.999907 | — | — | — | — |

At 64×64 the worst parameter was `layer1.1.bn2.bias.grad` (0.803604).
63/64 tensors failed strict checks at both smaller sizes. The largest
input returned only the forward tensor. Gradient quality there is unknown.

32×32 training `702d8467` used the preceding standard build. The three
additional guards do not apply to its recorded linear or matmul operands.
The [capture](optimisations.md#native-backward-diagnostics) recovered
backward execution but failed direction checks. The output already differs
in forward. Only `fc.bias.grad` passes, while the first convolution's
weight gradient has cosine 0.15040 and the final projection's weight
gradient has cosine 0.01589. Neither a matching overall norm nor completion
without fallbacks establishes correctness.

The final residual block shows the largest local concern. `layer4.1.bn2`
bias and weight gradient cosines are 0.8246 and 0.6166; `layer4.1.conv2`
weight cosine is 0.0073 with a 3.27× norm. The backward FX graph records
`getitem_96` and `getitem_97` as FP32. TTNN IR `%55`–`%57` squares the
saved inverse standard deviation in BF16 before widening. This pattern
occurs at all 20 BatchNorm layers. Five reduce only two values per channel.
The [isolated check](optimisations.md#aligned-singleton-batchnorm) retained
high cosine. Accumulated rounding and changed ReLU masks are plausible;
the full capture has no intermediate probes to establish causation.
