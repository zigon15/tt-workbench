# CNN correctness candidates for aligned TT-XLA

`--stack aligned --candidate aligned-cnn` tests the reference compiler and
runtime corrections on TT-MLIR `7dfb8586` and TT-Metal `cffd1752`. Use after
the [unmodified control](../../../benchmarks/presets/alignment-resnet18.json).
The focused BatchNorm check does not enable this broad patch set.

`fixes.json` pins seven unchanged reference patches by SHA-256. The suite
resolves them against `patches/fixes/`, orders the files by repository and
filename and archives the complete bytes. A changed or missing file blocks
new runs; old snapshots remain self-contained.

**Performance:** Unmeasured. The [aligned operator audit](../../../docs/stack-alignment.md#fix-audit)
isolates the reader, block-count, partial-sum, pool tie and mean corrections.
The scatter and FP32 configuration compiler regressions pass independently.
The unpatched
64×64 ResNet-18 control `dd0cb7ba` failed when a 264-byte reader page
exceeded the 256-byte allocation. Peak RSS was 4.86/30.31 GiB (partial).

[Metal 03](tt-metal/03-conv-partials.patch) depends on 02. The newer sharded factory already configures
depthwise unpacking. Preserve it unless non-depthwise FP32 partial reload is
required, and keep the upstream `pack_relu_config` calls in both tilize paths.
The width-sharded cancellation and unaffected depthwise controls passed.
L1 capacity near the allocation limit and integrated gradients remain
unverified. Retire only when
the unmodified compiler passes the [same tests](../../fixes/README.md)
and matched ResNet-18 checks. See the [audit](../../../docs/stack-alignment.md#fix-audit).
