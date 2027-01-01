# Direct unpadded readback

**Candidate · TT-XLA and TT-Crank · TT-MLIR · [combined verification](../../../docs/optimisations.md#native-kernel-candidates).**

## Problem

The [standard rewrite](../../fixes/sharded-readback/README.md) copies unaligned L1 shards to tiled DRAM before converting to row-major layout.

## Solution

Apply [the inverse of the standard guard](tt-mlir/00-restore-base.patch) first in the private build.

The [replacement](tt-mlir/01-aligned-native-readback.patch) lets `to_layout` request interleaved DRAM directly from TT-NN's `untilize_with_unpadding`. The verifier and decomposition share a predicate for static rank 2–4 BF16 tensors with full padded shard widths. Padded matrix heights require whole matrices per shard. Other unaligned readbacks retain the tiled copy.

## Performance

The [combined level 2 check](../../../docs/optimisations.md#native-kernel-candidates) reduced Tiny CNN training from 59 calls to 58. Tracked peak live memory stayed at 10,617,372 bytes. All four tensors matched the standard build exactly. The strict CPU mismatch below keeps these costs unranked.

| Blackhole TT-Sim cycles | Standard `2782f190` | Combined `292f1fbc` |
|---|---:|---:|
| Backward sharded-to-interleaved copy | 353 | Removed |
| Six backward unpadding calls | 4,674 | 6,115 |
| All dispatches, whole step | 131,750 | 132,845 |
| Gaps between dispatches | 67,419 | 66,301 |
| Device span | 199,169 | 199,146 |

The direct writer ran at `1000448`. The unpadding group cost 1,441 more cycles, exceeding the removed copy's cost. The 1,095-cycle increase across all dispatches nearly cancelled the 1,118-cycle reduction in gaps. This single measurement provides little reason to replace the standard copy. DRAM traffic and per-core L1 pressure remain unmeasured.

## Validation

`sharded_readback.mlir` passed FileCheck for widths 8, 16 and 47 and unchanged controls. The eligible rewrites omit the tiled copy.

**Tiny CNN 8×8, level 2 native backward (`14de9d61` → `03019505`).** The standard runtime IR copied the tiled `32×1×8×8` BF16 result to DRAM at `%32` before `to_layout` at `%33`. Dispatches `1000448` and `1001472` confirmed the copy and unpadding. The combined build emitted one `to_layout` at `%32`. Dispatch `1000448` ran `UntilizeWithUnpaddingDeviceOperation` directly from height-sharded L1 to interleaved DRAM. The padded batch completed.

All four tensors matched the standard build exactly. **Pre-existing mismatch:** `conv1.weight.grad` and `x.grad` retained 23 and three elementwise failures against CPU BF16 respectively. Parameter cosine was 0.999480 and norm ratio 0.998818. No failures were new or worse. Widths 16 and 47 still lack device checks, and this case does not resolve the separate [concat restriction](https://github.com/tenstorrent/tt-metal/issues/41504).
