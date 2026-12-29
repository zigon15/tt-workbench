# Narrow gradient readback on the aligned backend

**Candidate · TT-MLIR · aligned TT-XLA, TT-MLIR `4c8412231485`.**
Preserve valid shard dimensions while reading narrow gradients to the host.

## Problem

Tiny CNN, Residual CNN and encoder-decoder pass forward at level 2 but
fail during native backward (`c256a61c`). Converting from tiled to row-major
while still height-sharded in L1 produces physical shards of 32×8 or 32×16.
TT-NN checks that shape against the 32×32 input tile and aborts.
See [control IR and traces](../../../docs/model-correctness.md#aligned-tt-xla-execution-failures).

## Solution

The [pin](fixes.json) selects the [reference layout patch](../../fixes/sharded-readback/tt-mlir/07-sharded-readback.patch)
unchanged. For unaligned height-sharded inputs destined for the host,
move the tiled tensor to interleaved DRAM, then convert to row-major.
Aligned and interleaved inputs retain their existing paths. Independent
of the [matmul candidate](../aligned-matmul-tiles/README.md).

## Validation

The embedded `sharded_readback.mlir` covers widths 8, 16 and 47, aligned
widths 32 and 64 and an interleaved input. [Model checks](../../../benchmarks/campaigns/aligned-layout-recovery.json)
cover all three backward failures. All five FileCheck files passed on
[the combined build](../../../docs/optimisations.md#aligned-layout-recovery).
Native gradients returned; all 16 CNN tensors matched level 1 exactly.
Strict CPU mismatches remain visible and pre-existing.

## Performance

**Untimed · moderate risk.** Desharding added one DRAM copy for Tiny CNN
and Residual CNN and two for encoder-decoder. Temporary memory and NoC
traffic can increase. The [reference timing](../../fixes/sharded-readback/README.md#performance)
does not measure the aligned build.

## Limitations

The control returned no gradients. Execution recovery alone cannot
establish numerical correctness. This change preserves convolution arithmetic.
