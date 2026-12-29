# Keep Conv2d query padding in TTNN order

**Candidate · TT-MLIR `ed855b9814c7` · aligned TT-XLA.** Match compiler
constraint and cost queries to runtime geometry.

## Problem

TTIR lowering converts `[top,left,bottom,right]` to `[top,bottom,left,right]`.
The op model then applies the pooling permutation again. For a 32×64 input
with a 3×3 kernel and unit stride, TTNN padding `[1,0,2,0]` should give
31×64. The second swap instead gives 33×62.

## Solution

The [port](tt-mlir/01-conv-padding-queries.patch) inserts the
[reference helper](../../fixes/tt-mlir/09-conv-padding-order/README.md)
after `toGeluVariant`. Conv2d and its weight and bias preparation queries
pass padding through unchanged. Conv1d preparation supplies `[0,0,left,right]`.
Pooling and transposed convolution retain their existing conversions.

## Validation

`OpModelTest.Conv2dPaddingOrder` checks asymmetric, symmetric four-value
and symmetric two-value forms using the [Blackhole mock](../../fixes/tt-mlir/09-conv-padding-order/README.md#regression-setup).
The [host checks](../../../tests/test_backend_ports.py) verify identical
edits and regressions relative to the reference patch.

With only the regression added, the asymmetric query returned 64 tile
rows instead of 62. With the port (tree `609932acb390`) all five mock
tests passed, including the four weight and bias preparation controls
that also passed before the change. The [TT-NN host oracle](../../fixes/tt-mlir/tests/test_conv_padding.cpp)
confirmed 31×64 and 33×62 for the two orders, plus 32×64 and 32×66
for the symmetric controls.

### ResNet-18 stride-2 convolution

Experiment snapshot `06425f1523ef`, aligned TT-XLA Diagnostics, Blackhole
TT-Sim v1.10.8, `resnet18_transition_conv` 2×128×8×8, seed 7, BF16,
HiFi4/FP32, one cold native backward step, one worker, no timing or NoC.
The backward TTIR convolution uses `[1,1,0,0]`, which lowers to TTNN
`[1,0,1,0]`. The middle entries differ, exercising the ordering issue.

Level 2 control `0356c756` (build `b3e18466ae22`) passed forward, then stopped on the
[nine-row request for an eight-row grid](../../fixes/tt-mlir/08-shard-grid/README.md#why-the-transition-block-needs-two-grids).
Both `weight.grad` and `x.grad` are missing. Host RSS was 0.87/8 GiB
at failure.

With only the padding port, `88ccbdd4` (build `2e5b8ba874b7`, series
`7e4e7b6c7013`) selected a 9×8 grid for the 1152×256 weight-gradient
result. All three tensors passed strict CPU checks. Output, weight-gradient
and input-gradient relative L2 were 0.449%, 0.319% and 0.500%. Weight-gradient
cosine was 0.999995. `tt-profile compare` found identical forward outputs;
the failed control cannot establish gradient agreement. Model, fixture,
CPU hashes and profiles matched. No fallbacks or source changes.

Both recovered gradients matched the passing level 1 control `a9ffb2ba`
exactly on the same fixture. Across optimisation levels the forward output
differed by at most 0.03125, within tolerance. This comparison checks the
missing gradients; the optimisation levels differ.

At level 1, `a9ffb2ba` → `4a20911c` used the same builds and fixture
with op validation enabled and memory layout analysis off. Both passed
strict checks with no fallbacks or source changes. Output and both
gradients were identical. All three measured convolution configurations
on each build used HiFi4/FP32.

## Performance

Level 2 recorded 37 dispatches, 204,601,160 B tracked peak live memory and
1.12/8 GiB peak host RSS with the port. No speed comparison is valid
against the failed control.
Both level 1 runs recorded 37 dispatches, 144,011,308 B tracked peak
live memory and 1.05/8 GiB peak host RSS.

**Timing unmeasured · low risk.** The helper changes compiler geometry without
adding runtime operations. Corrected sizes can affect the selected layout,
L1 estimate and dispatches for asymmetric padding.

## Limitations

The slow-dispatch mock cannot measure kernel runtime. Padding order and
[cross-image halo capacity](../../fixes/tt-mlir/10-conv-halo-capacity/README.md)
are separate defects. This layer recovered without the general shard-grid
guard; other reshard queries can still overflow.
