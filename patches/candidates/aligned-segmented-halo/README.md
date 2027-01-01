# Segmented convolution halo

**Candidate · aligned TT-XLA · TT-Metal · [combined verification](../../../docs/optimisations.md#native-kernel-candidates).** Select `--candidate aligned-native-halo --candidate aligned-segmented-halo`. The [TT-MLIR replacement](../aligned-native-halo/README.md) removes the standard split once and queries TT-NN. This set changes the TT-NN path used by that query and by execution.

## Problem

Two independent image windows can exceed 65,535 pages even when packed together without a gap. The [original operator example](../../fixes/conv-halo-capacity/README.md#problem) requires 98,960 pages for a tile crossing the image boundary.

## Solution

The [patch](tt-metal/01-segmented-halo.patch) uses one image per L1 gather and at least two spatial height slices. The spatial slices let TT-NN pad short rows for its tiled writer. Each gather uses local halo indices. `padded_slice` reads the image from the original batch and `slice_write` writes that image's rows into a shared DRAM result. Weight preparation and execution plan for the same one-image grid.

## Performance

Unmeasured, high risk. This avoids a separate graph concat when selected. Each segment still dispatches a gather, convolution and write. The extra dispatches and repeated halo reads may outweigh the savings. Compare against both the standard split and native slicing alone.

## Validation and limitations

The [host regression](tt-metal/tests/test_segmented_halo.cpp) passed for geometry selection. The [combined compiler check](../aligned-native-halo/README.md#validation-and-limitations) kept the batch intact on the Blackhole mock. The resulting TTIR does not distinguish ordinary slicing from segmented gathers. Device coverage of image offsets, the final partial slice, packed weights, native gradients and the dispatch sequence remains missing.

Scope: automatic DRAM slicing, BF16, tiled output, unit stride, no groups or bias, 2–32 images and output widths below 32. One padded image including the writer's extra columns must fit. A clamped full-height segment is rejected. This schedules the existing halo kernel separately per segment; it does not fuse multiple segments into one device dispatch.
