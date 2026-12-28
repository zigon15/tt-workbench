# Aligned CNN fix selection

Use the [individual candidates](../README.md) on aligned TT-XLA (TT-MLIR
`7dfb8586`, TT-Metal `cffd1752`). The [layer campaign](../../../benchmarks/campaigns/alignment-layers.json)
tests each selected correction separately against its aligned control.

- For narrow convolutions apply `aligned-conv-reader` before
  `aligned-conv-blocks`. The [partial reload](../aligned-conv-partials/README.md)
  requires block counting. `aligned-conv-fp32` configures eligible kernels.
- Use `aligned-bn-buffers` alone for writable buffer isolation or
  `aligned-batchnorm` for isolation and saved variance. Apply
  `aligned-batch-mean` after the latter when testing both.
- `aligned-scatter` and `aligned-pool-ties` are independent.

`aligned-cnn` is reserved for saved suites. Its [original manifest](fixes.json)
pins seven reference fixes. Together with the unchanged [Metal 03](../aligned-conv-partials/tt-metal/03-conv-partials.patch)
these reproduce the original eight-file hash `1c85fc51ea64`. Saved snapshots
use their own bytes and order. The later L1 regression is separate.

**Performance:** See [isolated training costs](../../../docs/optimisations.md#aligned-cnn-layers).
The [combined block](../../../docs/optimisations.md#aligned-resnet-18-block)
is untimed. It reduced all gradient errors but introduced two new ReLU
mask errors. See [individual decisions](../../../docs/stack-alignment.md#aligned-candidate-decisions).
The [aligned operator audit](../../../docs/stack-alignment.md#fix-audit)
isolates the reader, block-count, partial-sum, pool tie and mean corrections.
The scatter and FP32 configuration compiler regressions pass independently.
The unpatched 64×64 ResNet-18 control `dd0cb7ba` failed when a 264-byte reader page
exceeded the 256-byte allocation. Peak RSS was 4.86/30.31 GiB (partial).
