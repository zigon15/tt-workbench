# Reject overflowing shard grids

The [TT-MLIR op-model guard and mock regression](tt-mlir/02-reject-overflowing-grid.patch)
target the reference compiler. ResNet-18 64×64 native backward reused an
eight-row layout for nine rows during `validateReshard`. `convertToTensorSpec`
threw before the op-model query could return an error. The guard calls
Metal's `can_shape_fits_shard_grid` before constructing `TensorSpec`.
No other candidate is required.

**Validation:** `OpModelLibMockDeviceBase.RejectReshardWithTooFewRows`
checks that a 288×64 request is rejected and the next 256×64 request
succeeds on the same device. The control threw. All 22 mock tests passed
[with only this guard](../../../docs/optimisations.md#isolated-layout-guards).
The [additional mock test](tt-mlir/03-test-grid-axes.patch) checks row
and column overflow independently on a 3×4 grid, followed by a legal query.
With the expanded tests, the control passed 21/23 and the guarded mock
passed 23/23. The mock build also included the readback pass; the TT-Sim
convolution used only the grid guard.
The [combined run](../layout-safety.md#validation)
completed backward but missed strict gradient limits. The failed control
provides no gradient comparison.

The [transition block](../../../models/README.md#layer-diagnostics) isolates
`layer3.0` at the spatial size used by the 64×64 network. In the saved
backward IR, the projection and main branch share an input. Their filter
gradient convolutions produce 512×256 and 1152×256 matrices respectively.
The latter needs nine rows of 128 elements. The [isolated block](../../../docs/optimisations.md#layout-guards-and-gradient-mismatches)
reproduced the overflow. With this guard alone, the compiler selected
8×8 and 9×8 grids and completed backward. Strict gradients still failed.
Isolating [the stride-2 convolution](../../../docs/optimisations.md#shard-fix-timing-controls)
preserved the overflow on the control. Both gradients then passed with
only the grid guard and matched standard level 1 exactly.
The [combined build](../../../docs/optimisations.md#combined-shard-promotion-evidence)
matched the isolated guard on all 19 block tensors. The unpatched block
returned no gradients, leaving attribution of the full mismatch inconclusive.

**Performance:** [Native backward](../../../docs/optimisations.md#shard-fix-device-costs)
on the isolated convolution took 736,448 median step cycles at level 2
versus 709,391 at standard level 1 (+3.81%). The unpatched level 2 crash
prevents an isolated cost comparison. Retire when
upstream rejects the illegal layout, recovers on the mock and passes
the affected workload without the guard.
