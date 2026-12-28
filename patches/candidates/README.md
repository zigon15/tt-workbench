# Candidate correctness fixes

Use `--candidate SET` in an [isolated build](../README.md#isolated-builds).
These fixes target the [reference pins](../../revisions.lock) unless marked
aligned. Each guide links the reproducer and removal criteria.

| Set | Problem | Validation and performance |
|---|---|---|
| [aligned-batchnorm](aligned-batchnorm/README.md) | Shared statistics and double variance correction | 20/20 checks passed; untimed |
| [aligned-cnn](aligned-cnn/README.md) | Reference CNN fixes on newer pins | Three convolution fixes isolated; untimed |
| [large-filter-gradient](large-filter-gradient/README.md) | AlexNet exceeds the buffer page limit | Inference unchanged; training failed checks |
| [reduction-shards](reduction-shards/README.md) | Bias gradients lose remote tiles and rank-one padding | 33/33 operator checks; exact classifier gradients |
| [shard-grid](shard-grid/README.md) | Resharding exceeds available rows or columns | 23/23 mock checks; isolated convolution passed, block gradients failed |
| [sharded-readback](sharded-readback/README.md) | Unaligned shards fail host transfer | Residual CNN passed; two CNNs reproduce standard level 1 gradient failures |

See [combined promotion evidence](../../docs/optimisations.md#combined-shard-promotion-evidence)
and [individual device costs](../../docs/optimisations.md#shard-fix-device-costs)
for the three sharding candidates. The former `layout-safety` set has
[separate historical results](layout-safety.md).
No upstream issues are known for the large filter or
reduction reproducers. Use [matched validation](../../benchmarks/README.md#campaigns)
on affected workloads and follow the [patch decision rules](../../AGENTS.md#patch-decisions).
Keep candidates opt-in until the user approves a change.
