# Scatter output row validation

**Standard · TT-NN in TT-Metal · aligned TT-XLA and TT-Crank.** Prevent overlapping
writes when a row-major scatter output row spans multiple pages.

## Problem

The two scatter writers use a logical row ID as a physical page ID.
In `f85c4f53:encoder_decoder_cnn` the optimiser selected a 32×256 FP32
result split across eight L1 cores. A row is 1,024 bytes, but each page
holds 128. Rows 0 and 8 start on the same core, just 128 bytes apart.
The output and decoder gradients match XLA; encoder gradients lose direction.

## Solution

The [TT-NN guard](tt-metal/01-scatter-row.patch) checks the computed
output page against the logical row in the validation shared by both writers.
Reject only split rows. The compiler can choose interleaved output or a
whole-row shard. Keep the existing restrictions on the three inputs.

## Performance

Untimed, moderate risk. The [combined check](../../../docs/crank.md#level-2-scatter-and-compiler-queries)
kept the result on one L1 core. This concentrates writes and can reduce
parallelism. Other shapes may need DRAM and extra conversions.

## Validation

Control `90e56508` reproduces the same layout and writer on the isolated
16×16 upsampler. The forward output is exact; input-gradient cosine is 0.011048.
`37b39c8b` returns both tensors exactly. All eight encoder-decoder tensors
match aligned XLA, including its five strict CPU mismatches.

The [direct tests](tt-metal/tests/test_scatter_row.py) passed 15/15 cases
on the same private simulator build. Both width-split layouts reject;
interleaved, height-sharded and single-core block layouts return exact
values for FP32 scatter, FP32 sum and BF16 sum.

## Limitations

This is a safety check. Native split-row scatter requires separate kernel work.
The input, index and source remain interleaved. No change to gather or
TOSA scatter.

## Upstream status

The aligned pin accepts split-row destinations. Remove when upstream
rejects these layouts or both writers handle them correctly. Verify
the direct boundary cases and exact Crank upsampling gradients.
