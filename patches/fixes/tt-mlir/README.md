# TT-MLIR standard fixes

Reference `c282803f`, aligned `7dfb8586`. [Application order](../series.json)
and [regression rules](../README.md#reproducing-and-retiring-fixes).

## All builds

- [01 · Scatter update ordering](01-scatter/README.md)
- [03 · BatchNorm buffer isolation](03-batch-norm/README.md)

## Aligned TT-XLA and TT-Crank

- [04 · Saved BatchNorm statistics](04-save-population-variance/README.md)

## Reference only

- [02 · Convolution accumulation](02-conv-fp32/README.md)
- [04 · Fused attention precision](04-sdpa-config/README.md)
- [05 · Dynamic residual additions](05-residual-guard/README.md)
- [06 · Explicit BF16 rounding](06-bf16-roundtrip/README.md)
- [07 · Unaligned gradient readback](07-sharded-readback/README.md)
- [08 · Reject overflowing shard grids](08-shard-grid/README.md)
- [09 · Preserve Conv2d padding order in op-model queries](09-conv-padding-order/README.md)
- [10 · Split convolutions that exceed cross-image halo capacity](10-conv-halo-capacity/README.md)
