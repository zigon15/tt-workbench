# Segmented convolution halo

**Candidate · aligned TT-XLA · TT-Metal · [combined verification](../../../docs/optimisations.md#native-kernel-candidates).** Select `--candidate aligned-native-halo --candidate aligned-segmented-halo`. The [TT-MLIR replacement](../aligned-native-halo/README.md) removes the standard split once and queries TT-NN. This set changes the TT-NN path used by that query and by execution.

## Problem

Two independent image windows can exceed 65,535 pages even when packed together without a gap. The [original operator example](../../fixes/conv-halo-capacity/README.md#problem) requires 98,960 pages for a tile crossing the image boundary.

## Solution

The [patch](tt-metal/01-segmented-halo.patch) uses one image per L1 gather and at least two spatial height slices. The spatial slices let TT-NN pad short rows for its tiled writer. Each gather uses local halo indices. `padded_slice` reads the image from the original batch and `slice_write` writes that image's rows into a shared DRAM result. Weight preparation and execution plan for the same one-image grid.

## Performance

Unmeasured, high risk. The [timed filter checks](../aligned-native-halo/README.md#performance) used ordinary height slicing or the standard split. Each segment would still dispatch a gather, convolution and write. The extra dispatches and repeated halo reads may outweigh the savings. Keep this extension separate from any decision to replace the TTIR guard.

## Validation and limitations

The [host regression](tt-metal/tests/test_segmented_halo.cpp) passed for geometry selection. The [combined compiler check](../aligned-native-halo/README.md#validation-and-limitations) kept the batch intact on the Blackhole mock. The resulting TTIR does not distinguish ordinary slicing from segmented gathers.

**Device path unverified.** Neither 224×224 input filter in `8d0175f3` dispatched per-image segments. The early TTIR query leaves the slice configuration unset. Later TT-NN validation can select an explicit slice axis with a count of zero, which lets TT-NN choose the count but fails the `!dram_slice_config_` condition in both weight preparation and execution. AlexNet used this explicit height path. ResNet-18 reached TT-NN as three independent convolutions. See [the IR and slice boundaries](../aligned-native-halo/README.md#input-filter-selection). Image offsets, the final partial slice, packed weights and native gradients specifically for segmented gathers remain unverified.

Scope: automatic DRAM slicing, BF16, tiled output, unit stride, no groups or bias, 2–32 images and output widths below 32. One padded image including the writer's extra columns must fit. A clamped full-height segment is rejected. This schedules the existing halo kernel separately per segment; it does not fuse multiple segments into one device dispatch.
