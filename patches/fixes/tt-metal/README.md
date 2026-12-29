# TT-Metal standard fixes

Reference pin `d04395ed8`. [Regression and removal rules](../README.md#reproducing-and-retiring-fixes).
See [aligned TT-Metal](../aligned/tt-metal/README.md) for its separate series.

- [01 · Convolution reader sizing](01-conv-reader/README.md)
- [02 · Convolution reduction block count](02-conv-blocks/README.md)
- [03 · FP32 convolution partial sums](03-conv-partials/README.md)
- [04 · Max-pool ties](04-pool-ties/README.md)
- [05 · BatchNorm mean rounding](05-batch-mean/README.md)
- [06 · Empty matmul tiles](06-matmul-tiles/README.md)
- [07 · Height reductions across width shards](07-reduction-shards/README.md)
- [08 · Pack convolution weights for the sliced input layout](08-conv-sliced-weight-packing/README.md)
