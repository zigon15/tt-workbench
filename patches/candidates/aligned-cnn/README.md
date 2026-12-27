# CNN correctness candidates for aligned TT-XLA

`--stack aligned --candidate aligned-cnn` tests the reference compiler and
runtime corrections on TT-MLIR `7dfb8586` and TT-Metal `cffd1752`. Use after
the unmodified control in the [alignment campaign](../../../benchmarks/campaigns/alignment-xla.json).

`fixes.json` pins seven unchanged reference patches by SHA-256. The suite
resolves them against `patches/fixes/`, orders the files by repository and
filename and archives the complete bytes. A changed or missing file blocks
new runs; old snapshots remain self-contained.

Metal 03 depends on 02. The newer sharded factory already configures
depthwise unpacking. Preserve it unless non-depthwise FP32 partial reload is
required, and keep the upstream `pack_relu_config` calls in both tilize paths.
The patch includes cancellation regressions. Check the width-sharded path,
depthwise convolution and L1 capacity before promoting. Retire only when
the unmodified compiler passes the [same tests](../../fixes/README.md)
and matched ResNet-18 checks. See the [audit](../../../docs/stack-alignment.md#fix-audit).
