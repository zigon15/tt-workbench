# Focus results · reference TT-XLA

Compare [device span](campaigns.md#measurement-limits) within each experiment. The Performance executor removes repeated backward work seen in Diagnostics. Level 1 improves convolution weight preparation and head concatenation. The [aligned baseline](optimisations.md#aligned-performance-baseline) uses different revisions and cold steps.

## Shared TT-XLA verification

[Campaign `5f1a0051`](../benchmarks/campaigns/focus-xla-verification.json) on Workbench `a231b37`, reference TT-XLA standard build `106d12b8`. Performance executor, batch 1, seed 7, BF16, HiFi4, FP32 accumulation, one worker, one warm-up and three measured steps with NoC. Inputs and CPU references matched within each model and mode. Median device spans in cycles. **Device inputs** changes only `const_eval_inputs_to_system_memory` to false at level 1; constant evaluation still runs on CPU.

| Model · input | Mode | Level 0 | Level 1 | Device inputs | Level 1 saving vs 0 | Max RSS / reserved GiB |
|---|---|---:|---:|---:|---:|---:|
| Tiny MLP · 128 | Inference | 18,687 | 18,687 | 18,693 | 0% | **3.27 / 3** |
| Residual CNN · 16×16 | Inference | 107,414 | 65,703 | 65,703 | 38.8% | 3.34 / 4 |
| Simple Transformer · 32×64 | Inference | 82,195 | 63,111 | 63,111 | 23.2% | 3.76 / 4 |
| Tiny MLP · 128 | Training | 90,266 | 90,266 | 90,296 | 0% | **3.29 / 3** |
| Residual CNN · 16×16 | Training | 1,269,076 | 416,557 | 401,468 | 67.2% | 3.96 / 5 |
| Simple Transformer · 32×64 | Training | 885,735 | 807,438 | 805,414 | 8.8% | 3.99 / 4 |

Level 1 reduced the sum of the three model medians by 29.2% in inference and 41.5% in training. All 18 captures passed strict CPU checks with complete timing and zero fallbacks. Both level 1 settings produced identical outputs and gradients at every step. Training parameter cosine / norm ratio: MLP 0.99999946 / 1.000008, CNN 0.99999264 / 0.999614, Transformer 0.99996477 / 0.998459. MLP exceeded its reservation in every capture.

Keep system-memory inputs as the shared default. Device inputs removed two CNN and one Transformer backward layout calls, saving 3.62% and 0.25% of training span respectively. They added 30 training cycles and six inference cycles on MLP and provided no inference gain. The alternate placement stays available via `--no-const-eval-inputs-to-system-memory`.

## Level 1 fusion and layout

The opt-in [activation and attention experiments](../patches/performance/README.md#activation-and-attention-fusion) target the unfused operations below. The counts in this section are from the standard build.

`tt-profile analyse SUITE:MODEL --step 1` for suites `18788a14` (inference) and `91bc796b` (training). Counts below cover one forward pass per model. Training includes the extra dispatches required to save backward inputs.

| Pattern across Focus | Inference | Training forward | Evidence |
|---|---:|---:|---|
| Bias expressed as a single `ttnn.linear` in IR | 7/7 | 6/7 | The first Transformer MLP projection has a separate bias add during training. |
| ReLU or GELU executed within the preceding device operation | 1/3 | 1/3 | Only the first CNN convolution includes ReLU. MLP casts to BF16 before ReLU. |
| Transformer LayerNorm | 3/3 | 3/3 | Three native LayerNorm dispatches. Backward is decomposed. |
| Fused scaled dot-product attention | 0/1 | 0/1 | Score matmul, scaling, softmax and value matmul remain separate. |

These counts cannot establish an overall fusion percentage. On the pinned stack:

- `TTNNFusing.cpp` registers ReLU for convolution. Its linear and matmul patterns require a direct, single-use input to GELU, SiLU or sigmoid. Tiny MLP has both a different activation and an intervening rounding cast.
- Transformer inference IR requests GELU on a linear op, but the selected matmul has `fused_activation=std::nullopt` and no user grid. TT-NN runs a separate `unary_chain` (`operations/matmul/matmul.cpp`, lines 355–360).
- The training graph returns the pre-bias matmul result and softmax probabilities for backward. Both have additional consumers, violating single-use checks in `TTIRFusing.cpp` and `TTIR/Transforms/Fusing/SDPAFusingPattern.cpp`. In inference the key permutation `[0,2,3,1]` also falls outside the latter's last-two-axis transpose pattern. The later TT-NN attention fusion pass defaults off.
- Binary activation fusion defaults off. None of the four inference adds or 16 training adds across Focus had post-activations. Only adjacent, eligible operations can benefit from the optional switch.

First measured step, full tracing. Layout and gap cycles are disjoint; [gaps](campaigns.md#measurement-limits) do not establish idle time.

| Model | Inference layout / gaps / span | Training layout / gaps / span |
|---|---:|---:|
| Tiny MLP | 6,601 / 7,599 / 18,699 | 38,513 / 25,955 / 90,272 |
| Residual CNN | 38,571 / 16,506 / 65,703 | 268,711 / 77,165 / 416,557 |
| Simple Transformer | 19,845 / 26,276 / 63,096 | 326,586 / 288,595 / 807,438 |

The CNN spent 148,915 cycles on six backward permutations. Transformer backward had 51 binary calls and 35 reductions. A separate native TT-NN `moreh_layer_norm_backward` exists, but expects tiled BF16 statistics; these graphs save FP32 statistics. The reference PJRT options do not expose a switch to select it. Metal trace replay requires fast dispatch; this TT-Sim setup uses slow dispatch.

### Fusion experiments

Workbench `bf67d45`, reference TT-XLA Performance, level 1, seed 7, BF16, HiFi4 and FP32 accumulation requested. Standard build `106d12b8` vs the [combined experiments](../patches/performance/README.md#activation-and-attention-fusion) on build `e63e56ce` (patch hash `fb6fe1a0`). The `binary` trial additionally enabled elementwise activation fusion. No defaults changed.

[ResNet-18 `f29dc50a`](../benchmarks/campaigns/resnet18-fusion.json), 32×32, one cold step, one worker, no NoC. Inference passed with identical outputs and complete timing. Standard and fusion both took 856,890 cycles. Binary fused eight residual ReLUs, reducing calls from 221 to 213 and cycles to 845,599 (1.32%). All three training attempts failed before backward dispatch: `ttnn.conv_transpose2d` validation required a missing `weights_dtype`. No training span or gradient result. No reported fallbacks. Maximum RSS was 4.00/6 GiB for inference and 7.40 GiB for training (reservations ≥28.94 GiB).

[Focus `bfde2402`](../benchmarks/campaigns/focus-xla-fusion.json), three workers, one warm-up, cycle-only. All 18 captures had complete timing and zero fallbacks. Only binary Transformer training failed: `block.mlp.2.weight.grad` relative L2 was 4.044% (limit 4%) on every step despite overall parameter cosine 0.999566. The switch fused GELU, three reciprocal square roots, erf and exp; the individual source of error is unresolved. MLP and CNN inference exceeded 3 GiB (peaks 3.26 and 3.25 GiB); training peaked at 3.28/3 and 3.32/5 GiB. Transformer stayed below 4 GiB.

Without binary fusion, single-worker confirmations (`e76a597a` → `d0d4e098`, `53009f62` → `c34eff49`) passed all 12 checks. Training tensors were identical. Transformer inference dispatched GELU and SDPA, but TT-NN defaulted to HiFi2 with FP32 accumulation disabled because the runtime and op model omitted the compute configuration. Only the corrected comparison below establishes the gain at matched precision.

### Fused attention precision

Workbench `0c29892`, standard build `106d12b8` vs `d3e01222` (patch hash `d6e5242a`). The same fusion sets with binary activation off, plus [sdpa-config](../patches/fixes/sdpa-config/README.md) and the now [retired SDPA precision control](../patches/archive/precision/sdpa-precision/README.md). Five compiler FileCheck runs passed. Current campaigns use the standard precision fix and omit both streaming stages. Reproduce the original builds from [saved snapshots on their original base](../patches/README.md#saved-selections).

[Focus `ed7a275c`](../benchmarks/campaigns/focus-xla-sdpa.json) used reference TT-XLA Performance level 1, BF16, batch 1, seed 7, one warm-up. All models shared HiFi4/FP32. Only fused SDPA varied. All 18 cycle-only captures and 12 single-worker NoC confirmations passed strict CPU checks with complete timing, matched fixtures and zero fallbacks.

**Simple Transformer inference, 32×64.** Device step span in cycles. Screens used three workers and one measured step; confirmations used three measured steps. CPU max absolute error was 0.03125 throughout.

| Attention | Screen | Confirmed median (range) | CPU relative L2 | Confirmation |
|---|---:|---:|---:|---|
| Unfused HiFi4/FP32 | 45,434 | 63,111 (63,096–63,174) | 0.4236% | `86b519e7` |
| Fused HiFi4/FP32 | 34,200 | **42,215** (42,211–42,222) | 0.4284% | `20401296` |
| Fused HiFi4/BF16 | 34,161 | 42,256 (42,246–42,281) | 0.4347% | `143ce1a7` |
| Fused HiFi2/BF16 | 34,198 | 42,299 (42,286–42,301) | 0.4319% | `07f78f9d` |

At matched precision the combined fusions saved **33.1%** vs level 1 and **48.6%** vs [level 0](#shared-tt-xla-verification). Calls fell from 25 to 21. IR replaced two matmuls, scaling and softmax with SDPA. The build also fuses GELU, so this comparison cannot isolate attention alone. Relative L2 vs standard was 0.2542%, max absolute difference 0.015625. Each trial's three SDPA dispatches matched its IR; all 18 other matmul dispatches retained HiFi4/FP32. TT-Metal's `sdpa_program_factory.cpp` selects legacy compute for FP32 accumulation and streaming v2 otherwise. Both use `sdpa.cpp`. The fused medians differed by ≤0.2% and the screen ordering changed. Keep HiFi4/FP32.

All three patched confirmations reproduced Tiny MLP 128 at 17,309 cycles (standard 18,687) and Residual CNN 16×16 at 65,703 (unchanged). At matched precision their outputs were identical to standard. The sum of Focus inference medians fell to 125,227 cycles, **15.1%** below level 1 and **39.9%** below level 0.

**Native training**, three workers and three measured steps without NoC: MLP 83,147 → 81,897 cycles (1.50%), CNN 198,070 and Transformer 594,909 unchanged. Every saved output and gradient matched the control; parameter cosines and norm ratios vs CPU matched [prior verification](#shared-tt-xla-verification). No training graph dispatched SDPA, so the streaming overrides were tested only in inference. No convergence measurement.

Peak host RSS: MLP exceeded 3 GiB in standard inference (3.26 GiB) and both training captures (up to 3.27 GiB). CNN screens exceeded 3 GiB (up to 3.25 GiB); CNN confirmations and training stayed within 4 and 5 GiB. Transformer stayed within 4 GiB. [ResNet-18 `75fdfb4a`](../benchmarks/campaigns/resnet18-sdpa.json) repeated the 32×32 regression check: both builds passed inference with identical outputs, 221 timed calls, no fallbacks and 856,890 cycles. Both training runs hit the same missing transpose-convolution `weights_dtype` before backward, with no gradient or timing result. RSS peaked at 3.98/6 GiB in inference and 7.40/26.97 GiB in training.

### SDPA config validation

[SDPA configuration](../patches/fixes/sdpa-config/README.md) alone (`fb14c22`, `e63e56ce` → `92fed96d`) changed the Transformer screen from HiFi2 without FP32 to HiFi4/FP32 (`ab8f596a` → `45f692df`, 34,198 → 34,200 cycles). Different arithmetic precludes a speed comparison. All 120 Focus training tensors matched (`53c6a515` → `7c2d355c`); training did not fuse SDPA. ResNet-18 32×32 inference remained at 856,890 cycles; both training runs stopped before gradients on missing `weights_dtype` (`7384ab94` → `acd16ccb`).

## Focus native option searches

Workbench `c79be0c`, standard reference build `106d12b8`, same Focus shapes, BF16, HiFi4, FP32 accumulation, batch 1, seed 7. Three workers, one warm-up and one measured step without NoC. Compare within each mode.

- [Training `b09f9b8f`](../benchmarks/campaigns/focus-xla-training.json): placing constant inputs on device while retaining CPU constant evaluation changed level 1 step cycles from 83,219 to 83,163 (MLP), 198,063 to 186,459 (CNN) and 594,703 to 592,916 (Transformer). CNN backward dropped from 46 to 44 calls. Disabling constant evaluation or moving evaluation itself to device nearly doubled CNN cycles. Disabling composites slowed Transformer training by 6.5%. D2M hit an allocation assertion in Transformer `GenericFusion` (fallback count unknown). The other 29 passed CPU and gradient checks with complete timing and zero fallbacks.
- [Inference `75a4dd29`](../benchmarks/campaigns/focus-xla-inference.json): 52 screens passed CPU checks with zero fallbacks; the two level 2 Transformer screens timed only 31/32 calls. Disabling composites removed three native LayerNorms and raised Transformer cycles from 45,434 to 182,310. Disabling AOTAutograd, using metadata or lazy execution, or enabling D2M gave no material gain. Host NHWC packing on the CNN removed the first permutation (36,436 → 31,103 cycles at level 1, excluding CPU packing). It requires image inference.
- All 12 inference confirmations passed. Three measured steps with NoC: level 0 → level 1 median cycles were 18,687 → 18,687 (MLP), 107,414 → 65,703 (CNN), 82,195 → 63,111 (Transformer). Level 2 reached 64,604 on the CNN. Small screening gains from disabling transpose fusion or constant evaluation on the Transformer disappeared. Neither search showed a benefit from disabling FX fusion alone or enabling DRAM saving.
- Peak RSS exceeded 3 GiB on MLP training (3.28 GiB), MLP inference and CNN inference screens (3.27 GiB each). CNN training stayed within 5 GiB; CNN inference confirmations and Transformer captures stayed within 4 GiB.

## Focus training levels

[Campaign `5ea71dc6`](../benchmarks/campaigns/focus-training-levels.json), Workbench `4895427`, reference TT-XLA `106d12b8`, Performance executor, standard build, batch 1, seed 7, BF16, HiFi4 and FP32 accumulation. Three workers, one warm-up and three measured steps without NoC. Median training step span in cycles. Levels 1 and 2 use the [13×10 compiler mock descriptor](../projects/profiler/src/profiler/op_model.py); level 0 skips the optimiser, so Workbench ranks it separately.

| Model · input | Level 0 `c31eee02` | Level 1 `9a8a89e5` | Level 2 `5ba0136f` | Best saving vs 0 | Peak RSS at 0 / 1 / 2 (reserved GiB) |
|---|---:|---:|---:|---:|---:|
| Tiny MLP · 128 | 83,147 | 83,147 | 100,194 | 0% | **3.28 / 3.28 / 3.30 (3)** |
| Residual CNN · 16×16 | 475,502 | 198,070 | Shard error | 58.3% | 3.31 / 3.32 / 3.32 (5) |
| Simple Transformer · 32×64 | 627,198 | 594,909 | Mismatch | 5.1% | 3.69 / 3.85 / 3.82 (4) |

Level 1 matched or improved every model. The [tiers](../projects/profiler/src/profiler/tiers.py) use it across models, including the MLP tie. All seven timed results passed strict CPU BF16 and gradient checks with complete timing and zero fallbacks. Selected gradient cosines were 0.99999946, 0.99999264 and 0.99996477 respectively in table order. Tiny MLP exceeded its reservation at all levels.

At level 1 the CNN IR prepares convolution weights for tiled inputs. The four backward interleaved-to-sharded calls fell from 237,515 to 2,851 cycles on measured step 1. Transformer backward uses native head concatenation and five fewer reshape calls. Level 2 added memory conversions to Tiny MLP (25 → 38 dispatches), rejected the CNN's 32×16 physical shard and failed Transformer gradients (cosine 0.90690, norm ratio 0.90931, 344/346 calls timed per step). Neither failure had a fallback or a usable step span.

## Focus training baseline

[Focus](../benchmarks/README.md#benchmark-tiers) campaign `2026-12-28_00-33-06Z_benchmark-focus_88d5bf76`, suite `47a3690d`, Workbench `cd9370a`, reference TT-XLA standard build `106d12b8`. Diagnostics (`--tt-mode metadata`), no optional patches. Batch 1, seed 7, BF16, metadata executor, level 0 requested, HiFi4 and FP32 accumulation observed on applicable dispatches. Three parallel workers, one warm-up and one measured native training step, device timing without NoC. The campaign took 76 s including setup.

| Model · input | Forward cycles | Backward cycles | Step cycles | Timed calls | Gradient cosine | Norm ratio | Max relative L2 | Peak RSS / reserved GiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Tiny MLP · 128 features | 16,685 | 126,733 | 144,498 | 39/39 | 0.99999946 | 1.000008 | 0.212% | **3.28 / 3** |
| Residual CNN · 16×16 | 61,628 | 412,788 | 475,528 | 70/70 | 0.99999258 | 0.999567 | 0.504% | 3.31 / 5 |
| Simple Transformer · 32 tokens × 64 features | 159,799 | 833,796 | 994,674 | 420/420 | 0.99996477 | 0.998459 | 2.336% | 3.84 / 4 |

Step span includes the gap between phases. All three pinned controls passed strict CPU BF16 and [parameter-gradient checks](campaigns.md#numerical-checks) with zero fallbacks. Tiny MLP exceeded its reservation by 0.28 GiB. These single-step results support [matched comparisons](campaigns.md#tier-comparisons); they do not measure convergence or run-to-run variability.

### Focus backward costs

On the [Focus baseline](#focus-training-baseline), `tt-profile analyse` with `--step 1 --phase backward` reports dispatch costs for backward. Its span table still covers the whole step. With no overlap, subtracting the sum of backward dispatch durations from the backward span isolates gaps **within** that phase. These gaps cannot establish device idleness.

| Model | Backward dispatch cycles | Gap cycles | Layout cycles (within dispatches) | Matmul or convolution cycles |
|---|---:|---:|---:|---:|
| Tiny MLP | 94,337 | 32,396 | 58,350 | 2,139 |
| Residual CNN | 350,612 | 62,176 | 320,777 | 17,115 |
| Simple Transformer | 458,677 | 375,119 | 252,452 | 18,352 |

- **Tiny MLP:** six tilize-with-padding calls cost 50,811 cycles. Four additional `FillPad` calls cost 15,471 cycles.
- **Residual CNN:** four interleaved-to-sharded conversions cost 237,529 cycles. TTIR lowers both filter gradients to convolutions with the original batch as channels. Events 114 and 124 feed those convolutions: 8,192 rows of one BF16 value each are converted from interleaved DRAM to nine L1 shards of 928×8. The TT-NN row-major reader issues reads per row. The other two conversions have 256 rows of 32 values. Six permutations add 43,742 cycles.
- **Simple Transformer:** the three LayerNorm modules account for 153 of 348 backward calls and 151,172 dispatch cycles. Forward uses `ttnn.layer_norm`; backward emits separate reductions, casts and elementwise operations.

The [worker](../projects/profiler/src/profiler/worker.py) calls `backward` once. TT-XLA's metadata executor synchronises output tensors before the worker's phase sync. Tiny MLP and Simple Transformer export a second backward graph (`g2`) repeating gradient work from `g1`. Its four MLP and 17 Transformer outputs correspond to the views and permutations returned by `tt_backward.py`. The CNN returns no such views and has no `g2`. The default executor uses `extract_compiled_graph` and emits only `g1` for backward. The experiment changes the executor and tagging together; it does not isolate the internal trigger for repeated execution.

Isolated executor change: standard suite `a2d11e0b` used the Focus preset with `--tt-mode default --optimization-level 0 --math-fidelity hifi4 --fp32-acc --workers 3 --no-patches`. Same build, fixtures and cycle-only capture settings. Backward calls fell from 31 to 17 for Tiny MLP and 348 to 195 for Simple Transformer. Residual CNN retained 50. Step spans were 83,219, 627,134 and 475,502 cycles respectively. All passed with complete timing, zero fallbacks and identical saved tensors across executors. Peak RSS was 3.28/3, 3.84/4 and 3.32/5 GiB respectively. Default execution lost dispatch source attribution.

### Focus executor confirmation

[Campaign `8e191d63`](../benchmarks/campaigns/focus-training-executors.json) on Workbench `a252c40`, same standard build, models, seeds and precision as the [Focus baseline](#focus-training-baseline). One worker, one warm-up and three measured training steps with NoC. Median device spans in cycles, metadata (`f4bb8197`) → default (`e0d171f3`):

| Model | Backward calls | Backward span | Step span | Step reduction | Peak RSS GiB (reserved) |
|---|---:|---:|---:|---:|---:|
| Tiny MLP | 31 → 17 | 135,870 → 70,618 | 155,591 → 90,266 | 42.0% | **3.30 → 3.29 (3)** |
| Residual CNN | 50 → 50 | 1,143,964 → 1,143,956 | 1,269,072 → 1,269,076 | None (+4 cycles) | 3.96 → 3.96 (5) |
| Simple Transformer | 348 → 195 | 1,172,070 → 655,560 | 1,402,676 → 885,735 | 36.9% | 3.98 → 3.98 (4) |

All six captures passed strict CPU BF16 and gradient checks with complete timing and zero fallbacks. `tt-profile compare` found zero absolute error between executors for every saved output and gradient, including warm-up. Forward dispatch counts were unchanged. Default execution lost source links; keep executor results separate. The default stage reused a warmer JIT cache, so elapsed host times cannot isolate executor overhead.

## Measurement controls

Tiny MLP 128 reference Performance L1 (`144a6be8` → `3a5107cd`, one worker, one warm-up, three measured steps with NoC) matched all outputs and 18,687 median cycles across build isolation. RSS exceeded 3 GiB on both builds (3.26 and 3.24 GiB).

On `7dc306e`, two-worker [Focus](../benchmarks/README.md#benchmark-tiers) with `--include-inference` used one warm-up and one measured step without NoC. Ordered `4b173aeb` and `--overlap --async-reports` `378be9fb` passed all six checks each, including native gradients, with zero fallbacks and complete device timing. Both recorded these spans:

| Model | Inference cycles | Training cycles | Max RSS / reserved GiB, inference · training |
|---|---:|---:|---|
| Tiny MLP 128 | 16,846 | 83,219 | 3.26 / 3 · 3.28 / 3 |
| Residual CNN 16×16 | 36,436 | 198,063 | 3.26 / 3 · 3.32 / 5 |
| Simple Transformer 32×64 | 45,434 | 594,703 | 3.74 / 4 · 3.77 / 4 |

Ordered queues took 33.5 and 70.6 s versus 43.2 s shared. First passing inference arrived after 19.8 versus 8.9 s. These are scheduling observations; keep [queue policy](campaigns.md#overlapping-captures) fixed in performance comparisons.
