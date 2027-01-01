# Reject overflowing shard grids

**Historical · reference TT-XLA.** Reject a layout that needs more core rows or columns than the device provides.

## Problem

ResNet-18 64×64 native backward reused an eight-row layout for nine rows during `validateReshard`. `convertToTensorSpec` threw before the op-model query could return an error. That stopped the entire search, even when a larger legal grid was available.

## Solution

The [op-model guard](tt-mlir/08-shard-grid.patch) calls Metal's `can_shape_fits_shard_grid` before constructing `TensorSpec`. A failed fit rejects only that choice. Checking both axes matters: spare columns cannot compensate for a missing row when shard dimensions are fixed.

## Validation

`OpModelLibMockDeviceBase.RejectReshardWithTooFewRows` checks that a 288×64 request is rejected and the next 256×64 request succeeds on the same device. The control threw. All 22 mock tests passed [with only this guard](../../../../docs/operator-results.md#isolated-layout-guards). The additional mock test checks row and column overflow independently on a 3×4 grid, followed by a legal query. With the expanded tests, the control passed 21/23 and the guarded mock passed 23/23. The mock build also included the readback pass; the TT-Sim convolution used only the grid guard. The [combined run](../../../fixes/layout-safety.md#validation) completed backward but missed strict gradient limits. The failed control provides no gradient comparison.

### Why the transition block needs two grids

The [transition block](../../../../models/README.md#layer-diagnostics) isolates `layer3.0` at the spatial size used by the 64×64 network. In the saved backward IR, the projection and main branch share an input. Their filter gradient convolutions produce 512×256 and 1152×256 matrices respectively. The latter needs nine rows of 128 elements. The [isolated block](../../../../docs/operator-results.md#layout-guards-and-gradient-mismatches) reproduced the overflow. With this guard alone, the compiler selected 8×8 and 9×8 grids and completed backward. Strict gradients still failed. Isolating [the stride-2 convolution](../../../../docs/operator-results.md#shard-fix-timing-controls) preserved the overflow on the control. Both gradients then passed with only the grid guard and matched standard level 1 exactly. The [combined build](../../../../docs/operator-results.md#combined-shard-promotion-evidence) matched the isolated guard on all 19 block tensors. The unpatched block returned no gradients, leaving attribution of the full mismatch inconclusive.

## Performance

[Native backward](../../../../docs/operator-results.md#shard-fix-device-costs) on the isolated convolution took 736,448 median step cycles at level 2 versus 709,391 at standard level 1 (+3.81%). The unpatched level 2 crash prevents an isolated cost comparison. **Low risk for valid grids:** the new check runs during compilation. Alternative grids can change device cost.

## Retirement decision

The shared stack recovered the affected layer with corrected padding alone. Reconsider if a reshard query aborts on an overflowing grid.

## Upstream status

Retire when upstream rejects the illegal layout, recovers on the mock and passes the affected workload without the guard.
