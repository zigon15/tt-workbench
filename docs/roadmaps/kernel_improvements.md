# Kernel improvements

After [model correctness](next_steps.md#current-priority-model-correctness), investigate native replacements in the order below. Keep the [standard fixes](../../patches/fixes/README.md) as matched controls under the [guard policy](../../AGENTS.md#validation-guards-and-native-kernel-fixes). Confirm the native path in compiler IR and dispatches. Check strict CPU results and native gradients before comparing device cycles, dispatches, NoC traffic and peak memory.

Priorities 1–4 have [opt-in replacements](../../patches/candidates/README.md#native-replacements). See [combined XLA verification](../optimisations.md#native-kernel-candidates) for coverage. Halo has two options: native DRAM slicing alone or with [segmented gathers](../../patches/candidates/aligned-segmented-halo/README.md).

## 1. Scatter across row boundaries

**Aligned TT-NN · [standard guard](../../patches/fixes/crank-scatter-row/README.md).** Both writers treat a logical row as one physical page. The [encoder-decoder check](../crank.md#level-2-scatter-and-compiler-queries) replaced an eight-core split with one full-row L1 shard. The following tilise and two memory conversions were already present. Tracked peak memory was unchanged; cycle cost is unknown.

Evaluate `noc_async_write_sharded`, already used by gather and slice, in both writers. Test partial-page offsets, full rows and split rows, then verify exact input gradients on the isolated Crank upsampler.

## 2. Transposed sharded matmul

**Aligned backend · four reader guards standard.** The [MLP checks](../optimisations.md#transpose-layout-checks) each added one dispatch with unchanged tracked peak memory. The [operator checks](../optimisations.md#sharded-matmul-readers) reproduced all three additional defects with exact BF16 inputs. ViT replaced two reshards with two explicit transposes at unchanged dispatch count and tracked peak bytes. Cycles and NoC cost remain unknown.

| Reader | Exposure | Native implementation to investigate |
|---|---|---|
| [Multicast A](../../patches/fixes/matmul-transpose-shards/README.md) | Transformer MLP backward | Correct local tile order and sender selection across cores for 1D and 2D multicast. |
| [Reuse A](../../patches/fixes/matmul-reuse-transpose-a/README.md) | Both ViT attention backward blocks | Route tiles by transposed row and column across cores. Check local and split matrices separately. |
| [Reuse B](../../patches/fixes/matmul-reuse-transpose-b/README.md) | Operator only | Reorder tiles within each matrix on the owning core, preserving batch offsets. |
| [Multicast B](../../patches/fixes/matmul-mcast-transpose-b/README.md) | Operator only | Map output columns to source rows in L1 and across DRAM banks. Retain the stride-aware height-sharded path. |

Start with the two A readers exercised by models. Retain one-tile, untransposed, interleaved and explicit-transpose controls.

## 3. Convolution halo capacity

**All stacks · standard.** The [halo rewrite](../../patches/fixes/conv-halo-capacity/README.md#performance) splits images and concatenates results when a tile spans more than 65,535 input pages. Six padded slices consumed 751,173 cycles in `dc6cf370`; the fraction attributable to splitting is unknown. Aligned ResNet-18 training at 224×224 (`763f9c74`) exceeded the page limit before dispatch. The [aligned filter checks](../optimisations.md#aligned-input-filters) used three convolutions plus concat on ResNet-18 (80,396,248 tracked peak bytes). AlexNet rose from 49 to 77 calls with peak live bytes falling from 47,408,176 to 47,190,400. These are combined checks; cycle and NoC costs are unknown.

Resolve the [operation model build issue](../../patches/candidates/aligned-native-halo/README.md#validation-and-limitations) and verify that TT-MLIR keeps the batch intact before testing device behaviour. Check whether native DRAM slicing already fits: packing alone (`4237fe1d`) matched all AlexNet filter tensors in 49 calls. Compare per-image TT-NN gathers where spatial slicing cannot fit. Check boundary-crossing tiles, shared output offsets, single images and oversized inputs.

## 4. Unaligned sharded readback

**All stacks · standard.** The [readback fix](../../patches/fixes/sharded-readback/README.md) copies tiled L1 shards to interleaved DRAM before row-major conversion. The [Residual CNN copy](../optimisations.md#shard-fix-device-costs) took 274 median cycles. The [aligned controls](../model-correctness.md#aligned-tt-xla-execution-failures) failed before returning gradients. The [combined build](../optimisations.md#aligned-layout-recovery) inserted one DRAM copy in Tiny CNN and Residual CNN and two in encoder-decoder. Aligned cycle and traffic costs are unknown.

The [compiler checks](../../patches/candidates/aligned-native-readback/README.md#validation-and-limitations) passed. Verify direct `untilize_with_unpadding` dispatches, widths 8, 16 and 47, aligned controls and exact gradient readback on device.

## 5. Remaining copies and conversions

Rank these by measured device cost. Skip permutations that compile away and copies absent from the target workload.

### Scatter update ordering

**All stacks · check whether the permutation materialises.** The [StableHLO lowering](../../patches/fixes/scatter/README.md) reorders updates before flattening. Crank enters at TTIR and skips this pass. The permutation's standalone cost is unknown.

If it incurs a copy, investigate reading updates in their original layout using the scatter dimension mapping. Test leading, interleaved and trailing window dimensions and exact decoder upsampling gradients.

### BatchNorm buffer copies

**All stacks · measure shared buffers first.** The [buffer isolation fix](../../patches/fixes/batch-norm/README.md) inserts `ttnn.assign` for shared writable statistics. Independent cost is unknown.

Investigate separate saved-statistics outputs that avoid copying shared inputs. Verify two layers sharing buffers, single-use controls, running updates, saved population variance and backward gradients.

### BF16 rounding fusion

**All stacks · defer until a workload shows material cost.** The [rounding guard](../../patches/fixes/bf16-roundtrip/README.md#performance) retains explicit narrowing. Diagnostic calls rose from 9 to 11 in inference and 18 to 22 in training. Measured ResNet-18 cycles were unchanged. [Crank BatchNorm](../crank.md#batchnorm-saved-statistics) added five to seven calls and 1,024–8,192 tracked peak bytes. Cycle cost is unknown.

Investigate folding the rounding operation into an adjacent kernel while preserving its exact position and ties-to-even semantics. Check the `257 → 256` boundary, the lossless reverse cast and exact gradients.
