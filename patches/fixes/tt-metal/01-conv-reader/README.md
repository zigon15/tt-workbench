# TT-Metal 01 · Convolution reader sizing

**Standard · reference and aligned TT-XLA.** Size the on-core index buffer
for the ranges that the convolution reader actually consumes.

## Problem

The reader fetches consecutive pixels as a range. Crossing an image row
can break that range. At output width one, every pixel in a 32-element
tile can need a separate start/end pair. The old 64-byte budget allowed
two bytes per pixel. The encoded page can need `4 + 32 × 4 = 132` bytes.

## Solution

The [reader allocation fix](01-conv-reader.patch) uses the encoded page
size when available. Before encoding, the L1 estimator budgets a header
per reader block and pairs at block and row boundaries, including shards
that start partway through a row.

## Validation

Run `test_conv_discontinuous_reader_indices` in
`tests/ttnn/unit_tests/operations/conv/test_conv2d.py` for widths 1 and 2.
Both passed with this fix alone in the [aligned audit](../../../../docs/stack-alignment.md#fix-audit).
Related: [TT-Metal #63941](https://github.com/tenstorrent/tt-metal/issues/63941).

## Performance

Aligned projection training, median device-step cycles:

| Input | Control | Reader fix | Result |
|---|---:|---:|---|
| [2×2](../../../../docs/optimisations.md#aligned-cnn-layers) | 2,022,332.5 | 2,022,332.5 | Unchanged |
| [4×4](../../../../docs/optimisations.md#recovered-projection-timing) | 264-byte page exceeded 256 B | 2,101,372.5 | Recovered; no speed comparison |

**Reference cost unmeasured · moderate risk.** The larger bound can rule
out a layout close to its L1 limit and change the chosen core grid.

## Upstream status

Retire when upstream reserves enough space for discontinuous segments and
passes both cases and affected CNNs without this fix.
