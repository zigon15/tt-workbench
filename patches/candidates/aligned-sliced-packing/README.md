# Pack filters for row-major convolution slices

**Candidate · TT-NN · aligned TT-XLA, TT-Metal `0d4ee36de69c`.**
Keep filter row spacing consistent with the sliced activation reader.

## Problem

`run_sliced_op` uses `padded_slice` to create row-major L1 shards.
Preparation can retain the original tiled input layout after selecting
multiple slices. For narrow inputs this [pads each filter row too far](../../fixes/conv-sliced-weight-packing/README.md#problem).

## Solution

The [pin](fixes.json) reuses the [reference TT-NN change](../../fixes/conv-sliced-weight-packing/tt-metal/08-conv-sliced-weight-packing.patch).
After slice selection, use the layout of the actual L1 input for multiple
slices. Preserve the search and the single-slice layout. Independent of
the [halo split](../aligned-conv-halo/README.md), which can expose this defect.

## Validation

Use the [one-hot test](../../fixes/conv-sliced-weight-packing/tt-metal/tests/test_conv_halo_single.py)
for a 55×55 filter and a 3×3 control. The [filter suite](../../../benchmarks/presets/aligned-input-filters.json)
checks both input and parameter gradients for native backward.

## Performance

**Untimed · low risk.** The corrected block size can change packed weight
storage and L1 use, without adding a device operation.

## Limitations

Applies to Conv2d weight preparation for multi-slice DRAM inputs.
An incorrect control cannot establish a speedup.
