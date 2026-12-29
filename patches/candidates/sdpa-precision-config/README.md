# Preserve fused attention precision

**Candidate · TT-MLIR `ed855b9814c7` · aligned TT-XLA.** Carry kernel
settings through scaled dot-product attention (SDPA).

## Problem

The aligned SDPA op lacks a compute configuration. Its runtime passes
`std::nullopt` to TT-NN. A graph requesting HiFi4 and FP32 accumulation
can therefore use different arithmetic after fusion. The reference diff
also expects surrounding convolution code excluded after a
[mask regression](../../archive/candidates/aligned-conv-fp32/README.md).

## Solution

The [port](tt-mlir/01-sdpa-precision-config.patch) applies the
[reference fix](../../fixes/tt-mlir/04-sdpa-config/README.md) against the
native matmul guard. It sets SDPA options before decomposition validates
the kernel, retains explicit overrides, and forwards the result through
the op model, code generation, FlatBuffer and runtime. A partial config
without fidelity uses HiFi2. An absent config retains native defaults.
The regular pass still handles other operations. No convolution patch is required.

## Validation

On the standard build the general config pass omitted the requested
HiFi4/FP32 settings and the explicit HiFi3 override in `sdpa.mlir`.
The SDPA-only pass option was unknown. The isolated port (tree `f3c6c8a0afb5`)
built `ttmlir-opt`, `ttmlir-translate` and `TTMLIRRuntime`. All three
`sdpa.mlir` FileCheck commands passed, including explicit HiFi3/FP32-off,
partial HiFi2 and unset settings. The native Conv2d multiple-option and
unset-packer checks and the large-K matmul guard also passed. The
[host checks](../../../tests/test_backend_ports.py) compare all edits with
the reference and check independent application.

The Blackhole mock passed the upstream decomposition, padding workaround
and two level 1 fusion files (`sdpa.mlir`, `sdpa_in_models.mlir`). Use
normal dispatch and a writable working directory: slow dispatch gave a
12×10 vs 11×10 grid mismatch and a read-only directory blocked watcher
output. Those attempts were **inconclusive**. For the upstream EmitC
fixture `transformer/scaled_dot_product_attention.mlir`, both causal and
masked calls retained HiFi4 and FP32 in TTNN IR, generated C++ and the
decoded size-prefixed FlatBuffer. Decomposition was disabled for this
serialization check.

### Fused Transformer inference

Experiment snapshot `06425f1523ef`, aligned TT-XLA Performance level 1,
Blackhole TT-Sim v1.10.8, Simple Transformer 32×64, BF16, seed 7, one
cold step and one worker. Both builds use [attention-permute](../../performance/attention-permute/README.md)
to expose a fused dispatch for this graph. Both request HiFi4/FP32.

Control `3ebac659` (build `bcdf2e46a845`) passed strict CPU checks
with output relative L2 0.435% and maximum absolute error 0.03125.
The TTNN SDPA op lacked `compute_config`. Its one `SDPAOperation`
dispatched HiFi2 with FP32 accumulation disabled. All six other matrix
dispatches used HiFi4/FP32.

Adding only the precision port (`073d948f`, build `fd10fce9546b`, series
`0ed279cc9ec5`) gave HiFi4 and `fp32_dest_acc_en=true` in TTNN IR and
on the fused dispatch. The six other matrix dispatches retained HiFi4/FP32.
Strict CPU checks passed at 0.434% relative L2 and 0.03125 maximum absolute
error. `tt-profile compare` found no new or worsened elementwise failures.
Model, fixture, CPU hashes, profile and matcher bytes matched across the
pair. Neither run recorded fallbacks or source changes.

## Performance

Both runs recorded 40 dispatches, 270,336 B tracked peak live memory and
0.76/4 GiB peak host RSS. Device timing and NoC were off. The precision
mismatch excludes the control from performance rankings.

**Timing unmeasured · moderate risk.** FP32 accumulation can select a different
kernel or change whether a fused operation fits in L1. The extra compiler
walk touches only SDPA configurations. [Reference measurements](../../../docs/optimisations.md#sdpa-config-validation)
do not measure the cost on this revision.

## Limitations

Rebuild compiler and runtime together and recompile graphs. Decode and
chunked operations have separate contracts. Device validation covers
fused inference only. Training gradients and Crank execution were not tested.
