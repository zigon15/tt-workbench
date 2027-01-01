# Sharded transpose readers

**Candidate · aligned TT-XLA · TT-Metal · [combined verification](../../../docs/optimisations.md#native-kernel-candidates).**

## Problem

Local buffers publish tiles in storage order. Transposing individual tiles cannot exchange off-diagonal tiles or select a different source core. The standard [multicast A](../../fixes/matmul-transpose-shards/README.md), [multicast B](../../fixes/matmul-mcast-transpose-b/README.md), [reuse A](../../fixes/matmul-reuse-transpose-a/README.md) and [reuse B](../../fixes/matmul-reuse-transpose-b/README.md) guards reject these cases.

## Solution

The [replacement](tt-metal/01-aligned-native-matmul.patch) keeps the physical shard maps and selects existing strided `TensorAccessor` reads for affected 32×32 BF16 operands. Reuse retains the work grid. Multicast records which buffers are local so cache hits refresh the correct addresses. The four readers share validation and factory code. Existing gather restrictions and height-sharded B handling remain in place.

## Performance

The [combined build](../../../docs/optimisations.md#native-kernel-candidates) used one fewer dispatch on Simple Transformer and seven fewer on ViT than the [standard guards](../../../docs/operator-results.md#sharded-matmul-readers). Tracked peak live memory stayed at 653,440 and 1,845,248 bytes respectively. Cycles and NoC traffic were not measured. Remote reads and L1 staging can offset the savings from removing transposes.

## Validation

The isolated MLPs exercise multicast A in backward. The four operator files cover both operands and require exact results. On the combined build (`14de9d61` standard → `03019505` candidates), both full models passed all strict CPU BF16 checks and matched their respective controls exactly.

- **Simple Transformer, 1×32×64:** The standard `32×128` transpose at `4289536` disappeared. Runtime IR `%74` uses block-sharded A with `transpose_a` on a four-core grid. Dispatch `4295680` confirms 2D multicast. The one-tile attention reuse control remains height-sharded at `4357120`.
- **ViT, 1×3×32×32:** The two attention value gradients used explicit transposes at `9549824` and `9731072` on the standard build. Candidate runtime IR `%144` and `%313` use `transpose_a` on `1×2×64×64` height-sharded L1 inputs. Reuse dispatches `9610240` and `9788416` ran on four cores, with a program-cache hit on the second. Across the model there were two fewer transposes, seven fewer sharded-to-interleaved conversions and two more interleaved-to-sharded conversions.

The cache hit alone cannot establish that every buffer address changed. General L1 fit, cache rebinding across all readers and global circular buffers remain unverified. Both B readers have direct operator coverage only.
