# Aligned FP32 convolution partials

**Archived · aligned TT-XLA.** The operator passed cancellation tests
but introduced five new ReLU mask errors in the residual block.

## Problem

When two large values nearly cancel, rounding the first partial sum to
BF16 can lose the small residual. Keeping it in FP32 requires more local
memory. The test must account for buffers already live on each core.

## Solution

The original tests required
[reader sizing](../../../fixes/tt-metal/01-conv-reader/README.md)
before block counting. The [aligned port](tt-metal/03-conv-partials.patch)
of [TT-Metal 03](../../../fixes/tt-metal/03-conv-partials/README.md) preserves
the newer depthwise unpacking and ReLU packing paths. It requests FP32
spill storage when the extra buffer fits alongside live L1 allocations.

## Validation

All three [cancellation tests](../../../../docs/stack-alignment.md#fix-audit)
passed, including width sharding. The [capacity regression](tt-metal/04-test-partial-capacity.patch)
checks exact fit and a one-byte deficit, with and without an L1 output.
An asymmetric projection stayed exact before, during and after pinning
all banks to under 130 KiB of available space. This tests live occupancy;
it does not prove that a different spill format was selected.

The [4×4 projection](../../../../docs/optimisations.md#aligned-convolution-isolation)
passed, but the 8×8 block acquired five new ReLU mask errors relative to
reader sizing and block counting. All seven block gradients still failed.

## Performance

The [4×4 projection](../../../../docs/optimisations.md#recovered-projection-timing)
took 2,102,923 median training cycles against 2,101,372.5 with reader
sizing and counting (+0.074%). Tracked peak was unchanged. The additional
FP32 buffer can exhaust L1;
when it cannot fit, BF16 spills can still lose cancellation residuals.

## Retirement decision

Keep native aligned partial storage. Revisit when a capacity-safe reload
passes cancellation and strict gradients without new mask errors. Suite
`6edcaadd` retains the original reader → counting → reload order, patch
bytes and base. The reference implementation remains standard.
