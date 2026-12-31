# Historical aligned CNN manifest

**Historical snapshot only.** This manifest reconstructs a mixed set of aligned fixes for pinned suites.

## Retirement decision

The combined set was split to isolate which fixes corrected the operator failures and which introduced ReLU mask errors. Use the aligned standard series for new runs and this manifest only to reproduce the original set.

On aligned TT-XLA (TT-MLIR `7dfb8586`, TT-Metal `cffd1752`), the [layer campaign](../../../../benchmarks/campaigns/alignment-layers.json) checks the [aligned standard series](../../../fixes/series.json).

Reader sizing, block counting and singleton mean rounding are standard. The [two FP32 experiments](../../README.md) are archived.

## Reproduction

`aligned-cnn` is reserved for saved suites. Its [original manifest](fixes.json) pins seven reference fixes. Together with the unchanged [Metal 03](../aligned-conv-partials/tt-metal/03-conv-partials.patch) these reproduce the original eight-file hash `1c85fc51ea64`. Saved snapshots use their own bytes and order. The later L1 regression is separate.

## Performance

See [isolated training costs](../../../../docs/operator-results.md#aligned-cnn-layers) and [recovered projection timing](../../../../docs/operator-results.md#recovered-projection-timing). The [combined block](../../../../docs/operator-results.md#aligned-resnet-18-block) is untimed. It reduced all gradient errors but introduced two new ReLU mask errors. See [individual decisions](../../../../docs/stack-alignment.md#aligned-candidate-decisions).

## Validation

The [aligned operator audit](../../../../docs/stack-alignment.md#fix-audit) isolates the reader, block-count, partial-sum, pool tie and mean corrections. The scatter and FP32 configuration compiler regressions pass independently. The unpatched 64×64 ResNet-18 control `dd0cb7ba` failed when a 264-byte reader page exceeded the 256-byte allocation. Peak RSS was 4.86/30.31 GiB (partial).
