# Spatial indexing in compiled Crank graphs

**Standard · TT-Crank / TT-MLIR · aligned level 0.** Support nearest-neighbour upsampling.

## Problem

The decoder indexes height and width together, keeping batch and channel dimensions. Crank accepts a single vector or indices covering all axes. It rejects this suffix in both modes.

## Solution

[Flatten the indexed suffix](tt-mlir/01-index.patch) within each independent prefix row. Broadcast the indices, normalise negative offsets and gather. Use sum scatter for accumulating updates so repeated indices contribute all gradients. Preserve the original single-index and full-index paths. [Cast truncation](../crank-cast-truncation/README.md) handles fractional nearest-neighbour coordinates.

## Validation

`test_spatial_index.py` checks broadcasting, negative indices, distinct channels and repeated updates. See the [decoder controls](../../../docs/model-correctness.md#tt-crank-results). The exact integer-index regression passed on `1cb83490`. Generated coordinates still failed there because constant evaluation rounded half indices to even. See [the combined checks](../../../docs/crank.md#compiled-operator-checks).

## Performance

**Untimed · moderate risk.** Broadcast indices and reduction updates require temporary memory and additional device work.

## Limitations

Static, nonempty trailing integer indices with a 32-bit spatial extent. Disjoint axes and non-accumulating writes remain unsupported.

## Upstream status

The aligned pin rejects partial indexed suffixes. Remove when upstream passes the direct and decoder checks and supplies the sum scatter used by [indexed pooling](../crank-pool-indices/README.md).
