# TT-Metal 01 · Convolution reader sizing

The [reader allocation fix and tests](01-conv-reader.patch) cover narrow
outputs where adjacent rows need separate index ranges. One 32-element
tile can require a 4-byte header and 32 start/end pairs, or 132 bytes.
The old bound allowed only 64. The new bound includes block headers and
row boundaries in both program creation and L1 estimation.

**Regression:** Run `test_conv_discontinuous_reader_indices` in
`tests/ttnn/unit_tests/operations/conv/test_conv2d.py` for widths 1 and 2.
Both passed with this fix alone in the [aligned audit](../../../../docs/stack-alignment.md#fix-audit).
Related: [TT-Metal #63941](https://github.com/tenstorrent/tt-metal/issues/63941).

**Performance:** Standard on reference and aligned TT-XLA. Reference cost
unmeasured. On aligned TT-XLA, [2×2 projection training](../../../../docs/optimisations.md#aligned-cnn-layers)
was unchanged at 2,022,332.5 median cycles. The [4×4 case](../../../../docs/optimisations.md#recovered-projection-timing)
recovered at 2,101,372.5 cycles. The control exceeded a 256-byte allocation
with a 264-byte page, so no speed comparison is possible. The larger bound
can affect shard selection.
Retire when upstream reserves enough space for discontinuous segments and
passes both cases and affected CNNs without this fix.
