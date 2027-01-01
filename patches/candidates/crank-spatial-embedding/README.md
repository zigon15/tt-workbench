# Crank spatial embedding

Untested TT-Crank performance candidate for aligned TT-MLIR.

## Problem

Nearest-neighbour upsampling indexes the same spatial positions for every batch and channel. Crank broadcasts the indices to each row. For 32 rows the tiled gather has only one tile row to distribute.

## Solution

[Lowering](tt-mlir/01-spatial-embedding.patch) recognises static power-of-two enlargement through float32 arange, zero offset, scaling and integer conversion. For widened BF16 input and a tile-aligned batch × channel count, transpose the flattened input to `[H×W, N×C]`, use one index per output pixel and restore NCHW order. For example, 32 channels enlarged from 16² to 32² use 1,024 indices instead of 32,768. Other indexing retains the original lowering. Backward still accumulates repeated indices by scatter.

## Performance

In standard compiled Crank L1 BF16 inference, seed 7, `7558d7e0:encoder_decoder_cnn` spent 785,443 of 852,474 cycles on gather. Extra transposes and table storage carry moderate cost. Savings are unknown.

## Validation

Offline patch application passed. Build and numerical checks remain outstanding. The narrow FX match can miss equivalent decompositions. Confirm index order, dtype, padding and repeated-index gradients before generalising the rewrite.
