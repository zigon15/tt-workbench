# TT-Metal standard fixes

Reference `d04395ed`, aligned `cffd1752`. [Application order](../series.json)
and [regression rules](../README.md#reproducing-and-retiring-fixes).

## All builds

- [01 · Convolution reader sizing](01-conv-reader/README.md)
- [02 · Convolution reduction block count](02-conv-blocks/README.md)
- [04 · Max-pool ties](04-pool-ties/README.md)
- [05 · BatchNorm mean rounding](05-batch-mean/README.md)

## Aligned TT-XLA and TT-Crank

- [01 · Saved population variance](01-save-population-variance/README.md)
- [03 · Projection gradient regression](03-test-projection-gradient/README.md)

## Reference only

- [03 · FP32 convolution partial sums](03-conv-partials/README.md)
- [06 · Empty matmul tiles](06-matmul-tiles/README.md)
- [07 · Height reductions across width shards](07-reduction-shards/README.md)
- [08 · Pack convolution weights for the sliced input layout](08-conv-sliced-weight-packing/README.md)
