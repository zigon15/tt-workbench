# TT-XLA operator results · Blackhole TT-Sim

These checks isolate lowering and kernel behaviour. [Model correctness](model-correctness.md) covers full graphs. [Stack alignment](stack-alignment.md#fix-audit) identifies which fixes apply to each revision. Timings are device cycles; tracked live bytes and host RSS measure different resources.

- [Matmul and transpose](#level-2-transformer-gradients)
- [Convolution and readback](#aligned-layout-recovery)
- [BatchNorm, pooling and scatter](#aligned-batchnorm)
- [Residual blocks and backward error](#aligned-resnet-18-block)
- [Reference layout and sharding costs](#isolated-layout-guards)

## Matmul and transpose

### Level 2 Transformer gradients

Reference TT-XLA Performance, batch 1, seed 7, BF16, HiFi4 and FP32 accumulation. Full `5adf0a36` standard suite `ba0caf44` reproduced the Simple Transformer 32×64 failure from `5ba0136f` on all three measured steps with matching model, fixture and CPU reference hashes. All 72 applicable dispatches used the requested precision. Forward cosine was 0.999991, parameter cosine 0.906902 and `block.mlp.0.weight.grad` cosine 0.482300 (relative L2 87.64%, limit 4%). Dispatch `4649984` used a transposed block-sharded L1 left operand. Level 1 `91bc796b` used interleaved DRAM with the same transpose and passed (weight cosine 0.999978). [Binary activation fusion](focus-results.md#fusion-experiments) affects `block.mlp.2.weight.grad` separately.

ViT parameter cosine fell to 0.060936 despite forward cosine 0.999980. PJRT folds the last-axis swap into `transpose_a`. In `blocks.1.mlp.0.weight.grad`, dispatch `10223616` placed 32×64 shards on x=1–2, y=2–3. Matmul `10224640` sent from x=1, y=2–5, including two cores outside the source grid. See the [multicast reader regression](../patches/fixes/matmul-transpose-shards/README.md).

### Transpose layout checks

Aligned TT-XLA Performance, Blackhole TT-Sim v1.10.8, TT-MLIR `91feaf7ddd2b`, TT-Metal `0a90c1d67012`, BF16, HiFi4/FP32, seed 7, one worker and one cold native backward step without timing or NoC. Control `92222b8b` used snapshot `bb9c515c11c9` and build `131b803b7c18`. Combined `795bf888` used [three transpose fixes](../patches/fixes/README.md#aligned-transpose-fixes) in the order listed, snapshot `05780799295d`, series `483001d61409`, build `65c66941886a`. Model, fixture and eager hashes matched. No source changes or fallbacks.

All control outputs passed. Both MLPs failed on the two weight gradients, with passing biases and input gradients. Both weight matmuls used `transpose_a` and the block-sharded 2D multicast reader. The projection stopped in `get_cb_info` with missing `weights_dtype`. Neither weight nor input gradients were returned.

Parameter cosine / norm ratio against eager CPU BF16. Calls and tracked peak live bytes cover a complete step. RSS is peak host GiB (control → combined / reservation). The failed projection control has only partial RSS.

| Training layer | Control | Combined | Strict CPU | Calls | Peak bytes | RSS GiB |
|---|---|---|---|---:|---:|---:|
| Transformer MLP, 32×64, L2 | 0.645875 / 0.646288 | 0.999992 / 1.000406 | Pass | 53 → 54 | 212,992 unchanged | 0.80 → 0.78 / 5 |
| ViT MLP, 64×64, L2, initial guard | 0.520370 / 0.940485 | 0.702740 / 1.013667 | Pre-existing mismatch | 53 → 55 | 323,584 unchanged | 0.81 → 0.79 / 5 |
| ViT MLP, 64×64, L2, revised guard | 0.520370 / 0.940485 | 0.999993 / 1.000299 | Pass | 53 → 54 | 323,584 unchanged | 0.81 → 0.79 / 5 |
| ResNet-18 projection, batch 2, 2×2, L1 | Backward failed | 0.999998 / 1.000021 | Pass | — → 36 | — → 547,967,576 | 1.04 → 1.79 / 6 |

The initial 2D guard cleared 9,461 Transformer weight errors. ViT still selected the same reader via 1D width sharding (`1494016`). Shared 1D/2D validation (`085c8084`) selected interleaved A for both transposes (`1480704`, `1510400`), clearing all 15,157 ViT failures. Outputs, biases and input gradients stayed identical. Both layers added one dispatch versus control.

**Operator validation and [promotion](stack-alignment.md#transpose-fix-promotion).** On the `085c8084` build, 12/12 matmul, 4/4 weight dtype and 1/4 shard consistency cases passed initially. The three stride-two cases stopped before comparison: the test device had zero `L1_SMALL` bytes for halo configuration. With `config_tensors_in_dram=True`, as in the projection IR, all four shard cases passed exact CPU checks on the same binaries. Only the test fixture changed. Logs: `output/diagnostics/transpose-regressions.pn0dHJa9/{device,fixture}.log`. All three fixes are standard on the aligned backend.

### Sharded matmul readers

Aligned Performance L2, `b66af114` → `4ebff851`, one cold native BF16 step, HiFi4/FP32, seed 7, one worker, no timing or fallbacks. The control already guarded multicast A. Both ViT attention value gradients used transposed height-sharded A (`9554944`, `9736192`). The combined guards replaced two reshards with explicit transposes (`9549824`, `9731072`). All six failing gradients fell from 4.16–5.30% to 0.75–1.10% relative L2. Simple Transformer retained legal single-tile sharding and matched all 20 tensors.

| Native training · control → combined | Strict parameters | Parameter cosine | Norm ratio | Calls | Peak live bytes | Host RSS GiB / reserved |
|---|---:|---:|---:|---:|---:|---:|
| Simple Transformer 32×64 | 18/18 → 18/18 | 0.999965 → 0.999965 | 0.998683 → 0.998683 | 365 → 365 | 653,440 → 653,440 | 0.86 → 0.88 / 4 |
| ViT 32×32 | 31/37 → 37/37 | 0.999814 → 0.999982 | 0.996467 → 0.996650 | 698 → 698 | 1,845,248 → 1,845,248 | 1.06 → 1.08 / 4 |

All 38 TT-NN tests passed, including 12 multicast A controls. Only reuse A was exposed by these two models. [Standard guards](stack-alignment.md#transpose-fix-promotion) require direct callers to choose legal alternatives.

| Guard | Control → combined | Scope and limitation | Decision |
|---|---|---|---|
| [Reuse A](../patches/fixes/matmul-reuse-transpose-a/README.md) | 5/8 → 8/8 | Split and local matrices; ViT recovers, tracked peak unchanged | Promote: rejects incorrect tile order, retains one-tile control |
| [Reuse B](../patches/fixes/matmul-reuse-transpose-b/README.md) | 5/8 → 8/8 | One or two batches; operator exposure only | Promote: rejects incorrect local tile order |
| [Multicast B](../patches/fixes/matmul-mcast-transpose-b/README.md) | 5/8 → 10/10 including two new single-tile cases | L1 1D/2D and DRAM 2D; operator exposure only | Promote: rejects unsafe width shards, keeps DRAM height shards |

## Convolution and readback

### Aligned layout recovery

[Aligned recovery](../benchmarks/campaigns/aligned-layout-recovery.json) `c12453a8` versus `a76102df` combined empty-tile validation and narrow readback on `6a85e0810fd6`. Performance, one cold BF16 step, seed 7, four-worker cap, HiFi4/FP32 on 41/41 applicable calls, no timing or fallbacks. [Failed controls](model-correctness.md#aligned-tt-xla-execution-failures) returned no gradients. All 16 CNN tensors matched level 1 `4288398c` exactly, including strict failures.

| Workload · level | Standard → combined | Calls | Peak live bytes | Host RSS GiB / reserved |
|---|---|---:|---:|---:|
| AlexNet 224 inference · 1 | SIGFPE → pass, output cosine 0.999986 | 50 | 267,294,028 | 1.48 / 9 |
| AlexNet 224 inference · 2 | SIGFPE → pass, output cosine 0.999992 | 46 | 264,082,764 | 1.52 / 9 |
| Tiny CNN 8 training · 2 | Readback failure → pre-existing mismatch | 59 | 10,617,372 | 0.79 / 5 |
| Residual CNN 16 training · 2 | Readback failure → pre-existing mismatch | 70 | 10,941,308 | 0.81 / 5 |
| Encoder-decoder 32 training · 2 | Readback failure → pre-existing mismatch | 215 | 28,885,020 | 0.95 / 5 |
| Tiny MLP 128 training · 2 | Strict pass → exact match | 40 → 40 | 681,216 → 681,216 | 0.78 → 0.75 / 3 |

TTNN inserts `to_memory_config` before untilizing. The L1-to-DRAM copies appear at `1000448` (Tiny CNN), `3100672` (Residual CNN) and `12087296`, `12130304` (encoder-decoder). AlexNet `588db6d6` and `1e399f76` also passed against level 0 `c556bd88`.

### Aligned input filters

[First convolutions](../benchmarks/presets/aligned-input-filters.json) at 224×224 separate packing errors from downstream activation changes. Aligned Performance L1 `6a41524d` → `f9246e30`, one cold native BF16 step, HiFi4/FP32, seed 7, one worker. The [four fixes](stack-alignment.md#layout-and-filter-promotion) restored execution. [Packing alone and row-major controls](model-correctness.md#input-convolution-checks) establish attribution for the isolated filters.

| Input filter | Calls | Tracked peak bytes | Host RSS GiB / reserved |
|---|---:|---:|---:|
| ResNet-18 · batch 2 | — → 59 | — → 80,396,248 | 1.00 (partial) / 30.94 → 1.00 / 31.23 |
| AlexNet · batch 1 | 49 → 77 | 47,408,176 → 47,190,400 | 0.98 / 30.94 → 0.93 / 31.23 |

Whole-model training `077d3928` used the same four fixes, one exclusive worker and no timing. [AlexNet](model-correctness.md#alexnet-training) and [ResNet-18](model-correctness.md#resnet-18-resolution-checks) still fail strict gradient checks. Missing control gradients prevent attribution at the recovered levels.

| 224×224 training | Standard → four candidates | Calls | Tracked peak bytes | Host RSS GiB / reserved |
|---|---|---:|---:|---:|
| AlexNet 0 | Pre-existing mismatch, all 18 tensors identical | 346 → 358 | 1,558,658,272 → 1,558,658,272 | 3.07 / 30.71 → 3.07 / 31.70 |
| AlexNet 1 | SIGFPE → 15/18 strict failures | 338 | 1,569,581,836 | 3.12 / 31.70 |
| AlexNet 2 | SIGFPE → 15/18 strict failures | 401 | 1,648,611,092 | 3.23 / 31.70 |
| ResNet-18 1 | Page limit → 61/64 strict failures | 2,483 | 5,915,353,904 | 7.86 / 31.70 |

### Startup and convolution candidate checks

Reference L2 native training, BF16, HiFi4/FP32, seed 7, one worker. Independent changes:

| Candidate / workload | Strict CPU checks | Median device span cycles | Peak host GiB (reserved) | Decision |
|---|---|---|---|---|
| [Tracy setup](../patches/archive/fixes/tracy-env-init/README.md) · encoder-decoder 32×32 Performance `bf865822` → `3dab35e0` | Pre-existing mismatch: 8/8 tensors identical, 54 unchanged failures | Untimed | 0.93 → 0.95 (5) | Promoted for import ordering only. The crash rate is unknown. |
| [Conv2d padding](../patches/fixes/conv-padding-order/README.md) · ResNet-18 stride-2 3×3, 8×8 Diagnostics `c3ddfec2` → `0bf5a01f` | Pass: 12/12 tensors identical, complete timing | 736,448 → 736,448 (0%) | 3.64 → 3.62 (8) | Promoted for query geometry. Mock runtime-cost tests remain inconclusive. |
| [Halo capacity](../patches/fixes/conv-halo-capacity/README.md) · AlexNet input filter 224×224 Performance `d6b4373d` → `bce25f39` | Inconclusive attribution: control stopped before gradients; candidate weight gradient failed | Untimed, invalid control | 0.88 (30.90, incomplete) → 0.99 (30.97) | Halo alone exposes the TT-NN packing defect. See [combined verification](#sliced-convolution-verification). |

### Sliced convolution verification

Blackhole TT-Sim, reference TT-XLA Performance level 2, BF16, HiFi4/FP32, native training, 1×3×224×224, seed 7. One cold step, one worker, no NoC. Both experiments used committed snapshot `6d79f11859a1` (`e8be9a0`), build `cd81966b70b2` and series `b5ed951bf596` (`conv-halo-capacity` then `conv-sliced-weight-packing`). Sources stayed stable; zero fallbacks.

| Workload | Strict CPU result | Device span | Calls | Tracked peak live bytes | Peak host / reserved GiB |
|---|---|---:|---:|---:|---:|
| [Input filter](../patches/fixes/conv-halo-capacity/README.md#performance) `dc6cf370` | Pass, 4/4 tensors | 7,141,228 cycles | 82/82 timed | 47,778,048 | 3.41 / 10.71 |
| AlexNet `5284537d` | Mismatch, 15 gradients failed | Untimed | 401 | 1,648,611,092 | 3.19 / 10.80 |

The [combined fixes](../patches/fixes/conv-halo-capacity/README.md#combined-layer-verification) restored the isolated filter (`15e4defb`), confirmed on the standard build `6063becc`. Full AlexNet retained 15 failing gradients.

#### AlexNet backward errors

`5284537d` passed forward (0.312% relative L2). The output bias reduction (`42203136`) was exact. The next bias sums a gated matmul result (`42212352`). The first failures in backward order are the hidden classifier gradients, before the input convolution. Relative L2 versus CPU:

| Backward order | Weight error | Bias error |
|---|---:|---:|
| `classifier.5` · output | 0.45% | 0% |
| `classifier.3` | 4.63% | 4.61% |
| `classifier.1` | 5.67% | 5.65% |
| `features.10` | 8.84% | 7.90% |
| `features.8` | 11.78% | 11.22% |
| `features.6` | 13.26% | 12.60% |
| `features.3` | 13.94% | 12.30% |
| `features.0` · input filter | 22.04% | 14.60% |

`x.grad` failed at 22.07%. Only four elements exceeded elementwise limits, all hidden classifier biases. Control `ba0caf44` stopped before gradients. Against [alternative contraction](../patches/archive/candidates/large-filter-gradient/README.md) `8a493567`, 16/18 tensors were identical, including 14 failing gradients. No new or worsened elementwise failures.

### ResNet-18 projection

Reference L1 `f7aa8c36` passed 32×32 inference at 856,890 cycles on both builds. Training stopped at missing `weights_dtype`, reproduced by `dfe401da`. Supplying BF16 exposed a second shard mismatch. See [weight inference](../patches/fixes/conv-transpose-weight-dtype/README.md), [shard consistency](../patches/fixes/conv-transpose-shard-consistency/README.md) and the [aligned projection](#transpose-layout-checks).

## Statistics and indexing

### Aligned BatchNorm

Aligned TT-XLA `batchnorm_check`, BF16 2×32×1×1, one native training step against eager CPU. All three [captures](stack-alignment.md#matched-validation) used identical model, fixture and simulator hashes, with zero CPU fallbacks and no precision patches, device timing or NoC. Cosine and norm ratio cover the four parameter gradients.

| Suite · build | Checks passed | Cosine | Norm ratio | Peak / reserved GiB |
|---|---:|---:|---:|---:|
| Standard `5ed32399` · `5d8e3fd0` | 7/20 | 0.940126 | 1.090551 | 0.80 / 3 |
| Original candidate `ca8f8528` · `6f37f1f2` | 20/20 | 1 | 1 | 0.77 / 3 |
| [Explicit saved statistics](../patches/fixes/save-population-variance/README.md) `2692352a` · `b1972f07` | 20/20 | 1 | 1 | 0.78 / 3 |

Both `ttnn.batch_norm_training` calls wrote `%1` and `%0`. Training outputs passed, but the first running variance was 4 (expected 2) and the second saved mean was 2 (expected 4). Four distinct `ttnn.assign` buffers restored exact statistics and gradients. Only the second evaluation differed, within tolerance (maximum error 0.0078125).

`2692352a` marks saved statistics explicitly in StableHLO. All 20 tensors matched the momentum-1 heuristic in `ca8f8528`. Unmarked momentum-1 regression tests passed.

### Aligned CNN layers

The following isolated comparisons and original combined block used pre-promotion bases. Reproduce them with their saved snapshots at `f8bfc6a` or `93f3e90` as recorded. New campaigns use the [aligned standard series](../patches/fixes/series.json).

Blackhole TT-Sim 1.10.8, [aligned TT-XLA](stack-alignment.md#configurations) Diagnostics level 0, native training, BF16, HiFi4, FP32 accumulation, D2M off, seed 7, one worker, no NoC. Model, fixture and eager CPU hashes matched per layer. No fallbacks or source changes. All four forward outputs were unchanged between builds and passed strict CPU checks.

[Cold checks](../benchmarks/campaigns/alignment-layers.json) `efa3c1b8`: one untimed step, standard `52e5fdad` → one candidate per layer. Errors are relative L2 against eager CPU BF16. All candidate checks passed.

| Layer · training input | Candidate · suite | Input gradient error | Weight gradient error | Host RSS control → candidate / reserved GiB |
|---|---|---:|---:|---:|
| ResNet-18 BatchNorm · 2×64×8×8 | `aligned-batchnorm` · `db358752` | 0.506% → 0.200% | 0.525% → 0.222% | 0.80 → 0.79 / 5 |
| ResNet-18 max pool · 2×64×16×16 | `aligned-pool-ties` · `54fb15d1` | **Fail** 2.585% → 0.131% | No weights | 0.75 → 0.77 / 5 |
| Decoder upsampling · 1×32×8×8 | `aligned-scatter` · `aec91d45` | **Fail** 142.398% → 0% | No weights | 0.80 → 0.79 / 5 |
| ResNet-18 projection · 2×256×2×2 | `aligned-conv-reader` · `174f3020` | 0.549% unchanged | 0.215% unchanged | 1.77 → 1.77 / 6 |

[Timed campaign](../benchmarks/campaigns/alignment-costs.json) `6a236782`: one warm-up and two measured steps, same builds and inputs. All six captures passed strict checks with complete dispatch timing. Median step spans include gaps. [Peak live](campaigns.md#measurement-limits) tracks allocations at dispatch timestamps and can miss scratch and circular buffers.

| Layer | Control → candidate suite | Median device cycles | Calls/step | Peak live bytes | Host RSS GiB |
|---|---|---:|---:|---:|---:|
| BatchNorm | `1099fd3d` → `2e48918d` | 277,824 → 274,827 (−1.08%) | 87 → 86 | 3,246,336 unchanged | 0.92 → 0.93 / 5 |
| Max pool | Failed control → `22ea7d9a` | 133,265.5 | 37 | 2,549,312 | 0.87 / 5 |
| Upsampling | Failed control → `8c72c2ec` | 873,708 | 60 | 5,500,224 | 0.88 / 5 |
| Projection | `9ffe4bd9` → `bed69c43` | 2,022,332.5 unchanged | 34 | 548,487,588 unchanged | 1.88 → 1.86 / 6 |

The single BatchNorm layer used `ttnn.save_batch_stats` and one fewer forward multiply. It does not measure buffer copies between shared layers. Projection matched on both measured steps and the warm-up. Pool and scatter costs are absolute: the failed controls were left untimed.

### Aligned standard verification

On aligned build `d72190393a9d` the two-layer statistics, BatchNorm, pool and upsampling checks passed and reproduced the isolated tensors. The separate singleton case required mean rounding.

| Check | Promoted → saved suite | Identical tensors | Peak / reserved host GiB |
|---|---|---:|---:|
| Two-layer statistics | `c736becd` → `2692352a` | 20 | 0.79 / 3 |
| ResNet-18 BatchNorm | `34d2f55e` → `db358752` | 4 | 0.79 / 5 |
| ResNet-18 max pool | `34d2f55e` → `54fb15d1` | 2 | 0.77 / 5 |
| Decoder upsampling | `34d2f55e` → `aec91d45` | 2 | 0.80 / 5 |

### Aligned singleton BatchNorm

`resnet18_final_batchnorm`, ResNet-18 `layer4.1.bn2`, 2×512×1×1. One cold native training step on aligned TT-XLA, Diagnostics level 0, BF16, HiFi4, FP32 accumulation, D2M off, seed 7, one worker. Fixture `a0e80a18be74`, no fallbacks. Both graphs used saved population statistics.

The [singleton mean fix](../patches/fixes/batch-mean/README.md) resolved 22/28 input-gradient failures per seed without new or worse errors. The remaining six strict discrepancies per seed are [accepted within this scope](known_issues.md#accepted). The 2×2 spatial control passed with all four tensors identical.

| Seed · standard → mean | Output failures resolved | Weight failures resolved | Input gradient relative L2 | Max input gradient error | Parameter cosine | Host RSS GiB / reserved |
|---|---:|---:|---:|---:|---:|---:|
| 7 · `34d2f55e` → `b210b3bf` | 10 | 5 | 49.594% → 0.374% | 105 → 0.5625 | 0.999565 → 0.999999 | 0.83 → 0.80 / 5 |
| 19 · `f2a817e1` → `fde7f3a1` | 4 | 0 | 49.146% → 0.604% | 61.5 → 0.6875 | 0.999970 → 0.999999 | 0.81 → 0.82 / 5 |

The separate two-layer diagnostic (`29aa6f30` → `232c1366`) preserved all 20 tensors and 2,025,088 peak bytes. One cold step fell from 472,925 to 449,935 cycles (157 → 155 calls, all timed). The failing singleton layer was untimed.

## Residual blocks and backward error

### Aligned ResNet-18 block

[ResNet-18 `layer1.0`](../benchmarks/presets/alignment-block.json), aligned Diagnostics L0, 2×64×8×8, cold BF16 training, HiFi4/FP32. Forward passed and all seven gradients failed on every build. The historical combination (`f8bfc6a`) reduced the final mask error count but introduced two new errors. All builds applied their own masks exactly.

| Build | Plain / probe suite | ReLU 1 / 2 mask errors (each of 8,192) | Parameter cosine / norm ratio | Host RSS plain / probe GiB (6 reserved) |
|---|---|---:|---:|---:|
| Standard | `da7373b0` / `039eff56` | 4 / 18 | 0.973563 / 0.613224 | 0.86 / 0.85 |
| BatchNorm only | — / `935f01b5` | 4 / 18 | 0.997348 / 0.998956 | — / 0.86 |
| Combined | `e77cf07c` / `f8ccff61` | 0 / 5 | 0.999225 / 0.999238 | 0.84 / 0.84 |

### Aligned convolution isolation

[Projection and block](../benchmarks/presets/alignment-convolution.json), same cold settings, ReLU probes on the block only. Reader sizing fixed a 264-byte request against a 256-byte allocation in 2×256×4×4 projection backward (`f6b82e9c` → `a28c41ac`). Block counting (`a5493785`) preserved all three projection and 16 block tensors with packing off.

Enabling FP32 packing alone (`2c9a04eb`) reproduced both new mask errors. Partial reloads (`6edcaadd`, `cc1922e07eb1`) introduced five despite reducing input-gradient error from 7.183% to 4.521%. Both arithmetic changes [remain archived](stack-alignment.md#aligned-candidate-decisions).

#### Recovered projection timing

[Campaign `c04be612`](../benchmarks/campaigns/alignment-projection-costs.json) at `10c4d76` predates reader promotion and the [FP32 retirements](../patches/archive/README.md). It used the same 4×4 projection, builds and settings as the cold checks with one warm-up and two measured native training steps. All strict CPU checks passed, all 36 dispatches per measured step were timed and no fallbacks occurred. Tracked peak was 548,551,076 bytes on every measured step; this can omit L1 scratch and circular buffers.

| Aligned candidate selection | Suite | Median device cycles | Peak / reserved host GiB |
|---|---|---:|---:|
| Reader sizing | `8d94030a` | 2,101,372.5 | 1.91 / 6 |
| Reader + block counting | `93016583` | 2,101,372.5 | 1.91 / 6 |
| Reader + block counting + partial reloads | `a93c691a` | 2,102,923 | 1.90 / 6 |

No speedup can be claimed against the failed standard control. Counting preserved both measured spans and all nine tensors across the three steps with packing off. Reloads added 1,550.5 cycles (+0.074%) relative to counting. The projection passed with the same errors as in the cold checks. The failing block remains excluded from timing and rankings.

#### Packed projection gradients

The [TT-NN regression](../patches/fixes/conv-blocks/tt-metal/03-test-projection-gradient.patch) checks both sides of the packing decision without the archived compiler override. It reproduces the stride-2, 1×1 projection and its input and weight gradient lowerings. It uses CPU autograd, two 4×4 images, BF16 small integers, HiFi4, FP32 accumulation and exact checks on Blackhole TT-Sim. The weight gradient swaps batch and channels and slices the top-left result of a dilated block-sharded convolution.

| Channels | Incorrect weight-gradient values, packing enabled: standard → counting | Packing disabled |
|---|---:|---|
| 128 → 256 | 25,488/32,768 → 0 | Exact on both |
| 256 → 512 | 102,406/131,072 → 0 | Exact on both |

Both forward and input gradients were exact. Counting passed 4/4 cases versus 2/4 on the reader-only tree.

### Isolated residual guard

[Residual guard](../patches/archive/fixes/residual-guard/README.md) campaign `6919d40e` compared `331c3ca1` and `4b207fa0` under [reference confirmation conditions](optimisations.md#standard-build-confirmation). Use the [original snapshots](../patches/README.md#saved-selections) for the paired builds. All 17 successful captures passed with complete timing and zero fallbacks. Peak RSS was 8.26/9 GiB. Median inference device span in cycles:

| Input | Control, both builds | Level 1 standard → guard | Level 2 standard → guard |
|---|---:|---:|---:|
| 32×32 | 1,100,008 | 358,083 → 356,864 | Shard failure → 339,962 |
| 64×64 | 1,299,104 | 433,872 → 433,872 | 378,085 → 378,085 |
| 224×224 | 1,885,731 | 590,370 → 590,370 | 760,024 → 760,024 |

At 32×32 both guarded graphs kept the final residual adds and all 20 folds. Level 1 relative L2 rose from 1.131% to 1.158%. The failed level 2 control provides no speed comparison.

### ResNet-18 correctness iteration cost

Reference TT-XLA Diagnostics, BF16, HiFi4/FP32, level 2, ResNet-18 64×64, batch two. Campaign `af62136e`, suite `909a1640`, build `dde6ad26`, residual and layout guards. One cold native step with cycle timing, no NoC, one worker. The capture took 1,321 s, including 487 s reported for compilation and 794 s for execution. Peak host RSS was 12.96/31.58 GiB. Gradient checks failed, so this is diagnostic evidence only.

`tt-profile analyse` attributed 42,723,527 of 55,366,579 cycles (77.2%) to layout operations. The 42 unattributed forward tilize-with-padding calls alone took 19,089,162 cycles. Events 1116 and 1127 expand BF16 512×512×3×3 weights from 4.5 MiB to a 512 MiB tiled shape. Forward IR also prepares compact 1×1×4608×512 convolution weights. The backward IR permutes the largest gradients back to 512×512×3×3. These costs are measured separately from the [inconclusive gradient experiment](../patches/archive/performance/p5-compact-gradients/README.md).

All 2,952 device calls had timing. Swap and memory pressure were recorded, so wall times describe this capture only. The 35,000 excluded mock calls are compiler work, not additional training steps. Level 2 searches sharded layouts. TT-MLIR caches stateless constraints but deliberately rechecks L1 capacity against live allocations. Mock counts alone cannot quantify the time saved by changing a pass. Use [quick checks](../benchmarks/README.md#quick-correctness-checks) to isolate a layer; whole-network confirmation remains necessary.

### Native backward diagnostics

[Aligned 32×32 results](model-correctness.md#resnet-18-resolution-checks) cover `702d8467`. Reference `73db3593` passed inference at 32, 64 and 224 pixels but failed native training at all three sizes.

[Layout safety `134a4dda`](../patches/fixes/layout-safety.md#validation) had three passes, three mismatches and one compile failure. [ReLU probes](../benchmarks/campaigns/relu-diagnostics.json) (`75d9a73b`) reproduced the gradient metrics. One cold BF16 step, seed 7, zero fallbacks, timing disabled. Every backward gate matched its own device mask.

| Last ReLU | Changed positions vs CPU | Incoming → outgoing gradient relative L2 | Squared error at changes |
|---|---:|---:|---:|
| ResNet-18 64×64 | 86/4096 | 0.096% → 16.72% | 99.997% |
| Tiny CNN 8×8 | 1/2048 | 0.112% → 4.52% | 99.95% |
| Encoder-decoder 32×32 | 4/8192 | 0.502% → 1.96% | 92.93% |
| Residual CNN 16×16 | 0/8192 | 0.438% → 0.448% | 0% |

The masks explain immediate error amplification. Their upstream cause remains uncertain. [Forward precision checks](../patches/precision/training-forward/README.md#results) changed arithmetic and did not recover every gradient.

### Focused correctness checks

Reference Performance L1, `eb640f3`, one untimed BF16 step, HiFi4/FP32. The [cast guard](../patches/fixes/bf16-roundtrip/README.md) preserved narrowing through TTNN. Input gradients matched on both builds. [Reduction ownership](../patches/fixes/reduction-shards/README.md#alexnet-output-layer) separately recovered classifier bias gradients.

| Mode · suites | Output relative L2 | Gain gradient relative L2 | Calls | Peak / reserved GiB |
|---|---|---|---|---|
| Inference `ea5b751f` → `55045d00` | 46.59% → 0 | — | 9 → 11 | 0.73 → 0.72 / 3 |
| Native training `3c0e87e8` → `32a818e4` | 46.59% → 0 | 53.38% → 0 | 18 → 22 | 0.74 → 0.73 / 3 |

## Reference sharding

### Isolated layout guards

Workbench `53ae80d`, reference TT-XLA Diagnostics level 2, TT-MLIR `3ef204e5`, TT-Metal `3cb68579`. Each pair used standard build `e8562be3` and one guard, identical model and fixture hashes, seed 7, BF16, HiFi4, FP32 accumulation, one worker and one cold Blackhole TT-Sim step. No device timing or NoC. Both controls failed, so their memory peaks are partial and no speed or memory savings can be inferred. Both candidates passed without fallbacks.

| Candidate · build | Workload · control → candidate | Strict CPU checks | Peak RSS / reserved GiB |
|---|---|---|---|
| [matmul-tiles](../patches/fixes/matmul-tiles/README.md) · `35e7da76` | AlexNet 224×224 inference `7171440e` → `0dd96781` | SIGFPE before dispatch → output relative L2 0.312%, max absolute error 0.0001221 | 1.16 → 1.51 / 9 |
| [sharded-readback](../patches/fixes/sharded-readback/README.md) · `9661560a` | Residual CNN 16×16 native training `998a34bc` → `bb60dd6c` | 32×16 shard error → 4/4 tensors passed, parameter cosine 0.999993, norm ratio 0.999614 | 0.80 → 0.78 / 5 |

### Layout guards and gradient mismatches

Level 2 Diagnostics with ReLU probes (`0864fd7`, one cold BF16 step, HiFi4/FP32). Readback converted narrow shards to interleaved DRAM. Grid validation rejected a nine-row layout on eight rows. The [combined checks](#combined-shard-promotion-evidence) distinguish known mismatches from missing controls.

| Workload | Control failure → candidate suite · build | Parameter cosine / norm ratio | Control → candidate RSS / reserved GiB |
|---|---|---|---|
| Tiny CNN 8×8 | 32×8 readback → `4b7fba5f` · `6f843fd2` | 0.999485 / 0.998609 | 0.77 → 0.79 / 5 |
| Encoder-decoder 32×32 | 32×16 readback → `4b7fba5f` · `6f843fd2` | 0.999875 / 0.999515 | 0.92 → 0.94 / 5 |
| ResNet-18 `layer3.0` 8×8 | Nine rows over eight → `810078db` · `3ed5eb83` | 0.998696 / 0.999839 | 1.46 → 2.06 / 8 |

### Shard fix timing controls

Workbench `6dd7e20`, standard `80562a02`, Blackhole TT-Sim, TT-XLA Diagnostics, native BF16 training, HiFi4, FP32 accumulation, seed 7, one worker, one cold untimed step without probes. Standard level 2 `3081cef7` reproduced all three failures. Each isolated candidate passed strict CPU checks and matched **all gradients** from standard level 1 `100b6717` exactly. The convolution output differed by 0.115% relative L2 between levels; the other two outputs were identical. No fallbacks.

| Workload | Level 2 failure → candidate suite | Gradient cosine / norm ratio | Peak host GiB: L2 control / candidate / L1 |
|---|---|---|---|
| Residual CNN 16×16 | 32×16 readback → `d2ed8fdf` | 0.999993 / 0.999614 | 0.78 / 0.81 / 0.78 (5 reserved) |
| ResNet-18 `layer3.0.conv1` 8×8 | Nine rows over eight → `773d4f34` | 0.999997 / 0.999750 | 0.82 / 1.10 / 1.02 (8 reserved) |
| AlexNet classifier 4096 | Bias error 123.83% → zero `6ba0f44e` | 1 / 1 | 0.89 / 0.90 / 0.89 (29.90 / 29.61 / 29.92 reserved) |

### Shard fix device costs

Campaign `d8bc51ea`, Workbench `7c6dac3`, same stack and settings as the [correctness checks](#shard-fix-timing-controls). One worker, one warm-up, three measured native training steps with device timing and no NoC. All ten captures passed strict CPU BF16 and gradient checks with no fallbacks, complete timing and verified HiFi4/FP32 dispatches. Model and fixture hashes matched within each pair. No source changes. The [current campaign](../benchmarks/campaigns/shard-costs.json) compares standard levels 1 and 2; use [saved selections](../patches/README.md#saved-selections) on the original revisions to reproduce the individual candidate builds.

**Affected paths:** standard level 1 `159b1f09` → level 2 with one candidate. Standard level 2 crashed or returned incorrect values on these workloads. The deltas include the compiler level change and cannot isolate patch overhead. Peak live memory covers [tracked pools](campaigns.md#measurement-limits).

| Workload · candidate suite / build | Median device-step cycles | Change | Calls/step | Peak live MiB | Peak host RSS / reserved GiB |
|---|---:|---:|---:|---:|---|
| Residual CNN 16×16 · readback `62fd53d4` / `9fad6ad4` | 198,049 → 202,601 | +2.30% | 64 → 68 | 8.80 → 10.43 | 3.29 → 3.32 / 5 |
| ResNet-18 `layer3.0.conv1` 8×8 · grid `ce03ccf0` / `46467149` | 709,391 → 736,448 | +3.81% | 36 → 36 | 137.36 → 195.15 | 3.52 → 3.62 / 8 |
| AlexNet classifier 4096 · reduction `59ddeebf` / `e76622d8` | 176,306 → 191,223 | +8.46% | 18 → 32 | 40.85 → 48.53 | 3.37/26.45 → 3.41/28.90 |

The Residual CNN copy took 274, 274 and 272 cycles. The grid case used 9×8 cores for 1152×256. The rank-one reduction stayed on 32 cores and added 14 memory conversions. All gradients matched level 1 exactly. Tiny MLP 128 at level 2 was unchanged across all four builds (173,076 cycles, 61 calls, 0.80 MiB tracked peak). All four exceeded the 3 GiB host reservation (3.29–3.30 GiB).

### Combined shard promotion evidence

Reference Diagnostics L2 `898de1c40430` combined readback, grid and reduction guards. Strict suite `716be1e3` passed all four isolated checks. Probed suite `771b49dc` matched the individual guards on all 43 tensors but failed strict CPU checks on each workload. `a7ff43a7` is excluded because its source fingerprint changed.

| Workload | Exact vs isolated | Strict CPU result and attribution | Peak / reserved GiB |
|---|---|---|---|
| Tiny CNN 8×8 | 8/8 vs `4b7fba5f` | Pre-existing mismatch: all eight also match standard level 1 `9ba2e663` | 0.79/5 |
| Encoder-decoder 32×32 | 16/16 vs `4b7fba5f` | Pre-existing mismatch: all 16 also match `9ba2e663` | 0.94/5 |
| ResNet-18 `layer3.0` 8×8 | 19/19 vs `810078db` | Inconclusive for the full backward pass: all five forward tensors match `d1302edd`, which stopped before returning gradients | 2.05/8 |
