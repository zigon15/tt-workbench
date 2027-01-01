# Sharded transpose readers

**Candidate · TT-XLA and TT-Crank · TT-Metal · [combined verification](../../../docs/optimisations.md#native-kernel-candidates).**

## Problem

Local buffers publish tiles in storage order. Transposing individual tiles cannot exchange off-diagonal tiles or select a different source core. The standard [multicast A](../../fixes/matmul-transpose-shards/README.md), [multicast B](../../fixes/matmul-mcast-transpose-b/README.md), [reuse A](../../fixes/matmul-reuse-transpose-a/README.md) and [reuse B](../../fixes/matmul-reuse-transpose-b/README.md) guards reject these cases.

## Solution

Apply [the inverse of the standard guard](tt-metal/00-restore-base.patch) first in the private build.

The [replacement](tt-metal/01-aligned-native-matmul.patch) keeps the physical shard maps and selects existing strided `TensorAccessor` reads for affected 32×32 BF16 operands. Reuse retains the work grid. Multicast records which buffers are local so cache hits refresh the correct addresses. The four readers share validation and factory code. Existing gather restrictions and height-sharded B handling remain in place.

## Performance

The [combined level 2 comparison](../../../docs/optimisations.md#native-kernel-candidates) used one fewer dispatch on Simple Transformer and seven fewer on ViT than the [standard guards](../../../docs/operator-results.md#sharded-matmul-readers). All 59 tensors matched exactly. The timed runs reproduced the sharded paths below. Tracked peak live memory stayed at 653,440 and 1,845,248 bytes respectively.

| Blackhole TT-Sim cycles, `2782f190` → `292f1fbc` | Simple Transformer | ViT |
|---|---:|---:|
| Backward matmul dispatches | 4,993 → 5,381 | 14,805 → 15,328 |
| Backward transposes | 19,004 → 18,784 | 30,203 → 29,721 |
| Backward sharded to interleaved | 6,077 → 6,048 | 11,867 → 10,085 |
| Backward interleaved to sharded | 2,629 → 2,599 | 5,741 → 6,153 |
| All dispatches, whole step | 361,289 → 361,336 | 766,111 → 764,580 |
| Gaps between dispatches | 396,528 → 395,496 | 760,614 → 753,294 |
| Device span | 757,817 → 756,832 | 1,526,725 → 1,517,874 |

Forward spans were identical. Backward matmul cost rose by 388 and 523 cycles across 16 and 35 calls respectively. Simple Transformer's smaller gaps offset a 47-cycle rise in summed work. ViT saved 1,531 dispatch cycles and 7,320 gap cycles. These are grouped costs from one step on the combined build. NoC traffic, per-core staging and repeat variability were not measured. The small span reductions depend heavily on simulator gaps, so retain the guards pending cache rebinding checks and evidence of a repeatable benefit.

## Validation

The isolated MLPs exercise multicast A in backward. The four operator files cover both operands and require exact results. On the combined build (`14de9d61` standard → `03019505` candidates), both full models passed all strict CPU BF16 checks and matched their respective controls exactly.

- **Simple Transformer, 1×32×64:** The standard `32×128` transpose at `4289536` disappeared. Runtime IR `%74` uses block-sharded A with `transpose_a` on a four-core grid. Dispatch `4295680` confirms 2D multicast. The one-tile attention reuse control remains height-sharded at `4357120`.
- **ViT, 1×3×32×32:** The two attention value gradients used explicit transposes at `9549824` and `9731072` on the standard build. Candidate runtime IR `%144` and `%313` use `transpose_a` on `1×2×64×64` height-sharded L1 inputs. Reuse dispatches `9610240` and `9788416` ran on four cores, with a program-cache hit on the second. Across the model there were two fewer transposes, seven fewer sharded-to-interleaved conversions and two more interleaved-to-sharded conversions.

The cache hit alone cannot establish that every buffer address changed. General L1 fit, cache rebinding across all readers and global circular buffers remain unverified. Both B readers have direct operator coverage only.
