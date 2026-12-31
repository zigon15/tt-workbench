# Transposed width-sharded right operand in multicast matmul

**Standard · TT-NN · aligned TT-XLA and TT-Crank.** Protect `A @ Bᵀ` in 1D and 2D multicast.

## Problem

`reader_bmm_tile_layout_in1_sender_writer_padding.cpp` uses local tiles for L1 width shards and contiguous stripes for DRAM width shards. Neither reader swaps the source tile rows and columns. A column of B becomes a row after transposition, changing which tiles each sender must supply.

## Solution

The [multicast validator](tt-metal/01-check-mcast-transpose-b.patch) rejects multi-tile width-sharded B with `transpose_b`. The height-sharded DRAM reader applies transpose strides within each matrix and remains available. Single tiles, interleaved B and untransposed products keep their existing paths. The patch applies after the [standard A guard](../matmul-transpose-shards/README.md).

## Validation

`test_mcast_transpose_b.py` checks L1 1D and 2D senders, DRAM width and height sharding, a single tile, exact BF16 readback and legal alternatives. The DRAM width control returned 14,336 wrong values out of 16,384. All ten cases passed on the [combined build](../../../docs/operator-results.md#sharded-matmul-readers).

## Performance

**Untimed · moderate risk.** Interleaving or transposing weights may increase transfers and temporary memory use.

## Limitations

Direct callers must change the layout or explicitly transpose the weights. The guard conservatively excludes multi-tile width shards even when a particular assignment might work. DRAM was tested with 2D multicast.

## Upstream status

Remove when upstream rejects unsafe layouts or maps transposed tiles correctly and passes the L1 and DRAM regressions including height shards.
