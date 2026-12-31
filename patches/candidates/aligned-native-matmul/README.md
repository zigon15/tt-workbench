# Sharded transpose readers

**Candidate · aligned TT-XLA · TT-Metal · [combined verification](../../../docs/optimisations.md#native-kernel-candidates).**

## Problem

Local buffers publish tiles in storage order. Transposing individual tiles cannot exchange off-diagonal tiles or select a different source core. The standard [multicast A](../../fixes/matmul-transpose-shards/README.md), [multicast B](../../fixes/matmul-mcast-transpose-b/README.md), [reuse A](../../fixes/matmul-reuse-transpose-a/README.md) and [reuse B](../../fixes/matmul-reuse-transpose-b/README.md) guards reject these cases.

## Solution

The [replacement](tt-metal/01-aligned-native-matmul.patch) keeps the physical shard maps and selects existing strided `TensorAccessor` reads for affected 32×32 BF16 operands. Reuse retains the work grid. Multicast records which buffers are local so cache hits refresh the correct addresses. The four readers share validation and factory code. Existing gather restrictions and height-sharded B handling remain in place.

## Performance

Unmeasured. Avoiding a transpose or reshard can increase L1 staging space and remote tile traffic. See the [working controls](../../../docs/operator-results.md#sharded-matmul-readers).

## Validation

The [MLP checks](../../../docs/optimisations.md#native-kernel-candidates) exercise multicast A in backward. The four operator files cover both operands and require exact results. Cache hits with new addresses, general L1 fit and full ViT attention backward remain unverified. No new support is claimed for global circular buffers.
