# Unaligned gradient readback

**Standard · TT-MLIR · both TT-XLA stacks and TT-Crank.** Read narrow gradients back to the host without constructing an invalid shard.

## Problem

In small CNN backward graphs, TT-NN tried to build a tiled layout from a 32×8 or 32×16 row-major output shard. Neither width fills a 32-column tile. Converting the layout while the tensor was still split across cores left the conversion with a narrow shard.

## Solution

For unaligned height-sharded L1 inputs destined for the host, the [guard](tt-mlir/07-sharded-readback.patch) changes the order:

```text
Tiled L1 shards → interleaved DRAM → row-major conversion → host
```

The conversion now operates on the interleaved tensor. Aligned and already interleaved inputs avoid the copy. The existing tilize workaround is unchanged.

## Validation

On [aligned TT-XLA](../../../docs/operator-results.md#aligned-layout-recovery), FileCheck reproduced missing conversions at widths 8, 16 and 47. All five layout files passed with the fix. Tiny CNN, Residual CNN and encoder-decoder completed level 2 backward. All 16 tensors matched level 1 exactly, including the [pre-existing strict mismatches](../../../docs/model-correctness.md#small-cnn-gradients).

On TT-MLIR `3ef204e5`, `sharded_readback.mlir` failed at widths 8 and 16 on the control. With only this guard, all five `DecomposeLayouts` files passed FileCheck using the default descriptor. The width 32 IR was byte-identical, with no extra copy. Matrix checks cover 96×47 on three cores, an aligned 96×64 matrix and an interleaved 96×47 control. The original compiler missed the copy for 96×47 height sharding. All six cases passed with the guard; both matrix controls avoided the copy.

### Native backward

[This guard alone](../../../docs/operator-results.md#isolated-layout-guards) recovered Residual CNN backward. [Isolated ReLU probes](../../../docs/operator-results.md#layout-guards-and-gradient-mismatches) showed that Tiny CNN and encoder-decoder now complete level 2 backward. All 24 tensors matched standard level 1 exactly, including its CPU mismatches. The [combined build](../../../docs/operator-results.md#combined-shard-promotion-evidence) preserved all 24 and passed Residual CNN. Both strict CNN failures are classified as pre-existing. Use the [native backward preset](../../../benchmarks/presets/sharded-readback.json) with `--no-patches` to verify the reference build.

## Performance

Aligned Tiny CNN and Residual CNN each used one additional DRAM copy; encoder-decoder used two. **Moderate risk** from extra traffic and temporary storage. Aligned cycles and incremental peak memory are unknown.

The [extra DRAM copy](../../../docs/operator-results.md#shard-fix-device-costs) took a median 274 cycles. Residual CNN 16×16 native training took 202,601 median step cycles at level 2 versus 198,049 at standard level 1 (+2.30%). The unpatched level 2 crash prevents an isolated step comparison.

## Upstream status

Retire when the upstream readback handles both widths and the affected models pass without this change.
