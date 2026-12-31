# Notes

## Top priority: model correctness at optimisation levels 0, 1 and 2

See the [roadmap](docs/roadmaps/next_steps.md#current-priority-model-correctness) and check [known issues](docs/known_issues.md) before adding work.

### TT-Crank

- [ ] Track the [ResNet-18 gradient regression](docs/crank.md#local-batchnorm-and-relu-checks) separately (`42b91d40` → `8434e53a`, level 0, 64×64, batch two, seed 7). All 80 local BatchNorm checks pass. The stem convolution already differs from CPU; changed ReLU masks amplify the gradient error.

## Inference optimisation

### Test Crank performance candidates

- [ ] Check application and build of the [three untested sets](patches/candidates/README.md#crank-performance-candidates) on aligned TT-MLIR with standard fixes. Use one private compiled Crank build with `--candidate crank-spatial-embedding --candidate crank-parameter-tiling --candidate crank-pool-flatten`.
- [ ] Spatial embedding: decoder upsample and Encoder-decoder CNN. Verify embedding replaces gather, exact pixel order, repeated-index scatter sums, and fallback for arbitrary indices, FP32 sources and unsupported scales.
- [ ] Parameter tiling: Tiny MLP and AlexNet. Check weight/bias tiling dispatches, cold and repeated binding, replacement, aliases, mutation/version checks, host time, peak RSS and padded transfer sizes. Verify training bypass.
- [ ] Pool flatten: compare rectangular and batched pool → flatten against CPU, check indexed pooling and additional consumers, and inspect AlexNet IR for transpose, padding and reshape costs. Verify feature order and native gradients.
- [ ] Compare strict CPU tensors and gradients, fallbacks, complete step cycles, dispatches and memory. Reuse matched standard controls (`7558d7e0` inference, `9883a1bd` training): L1, seed 7, BF16, one worker, one cold timed step, no NoC. Report combined effects; isolate only unexplained differences. Keep ResNet-18 excluded.

### Other investigations

Use shared level 1 as the baseline. Keep routine training performance sweeps paused. See the [roadmap](docs/roadmaps/next_steps.md).

- [ ] Trace avoidable layout conversions, padding and copies.
- [ ] Isolate attention and GELU fusion; recover missing level 2 Transformer timings.
- [ ] Confirm passing candidates with single-worker traces before Tune.
- [ ] Separate ResNet-18 study: await approval.

## Trace Explorer

- [ ] Investigate the offscreen TT-NPE playback test on this host. `test_simulated_playback_and_exports` in `projects/trace-explorer/tests/test_npe_playback.py` advances from cycle 60 to 61 instead of 62 at 100 cycles/s over a simulated 20 ms. Reproduced on `4956aba` before the history changes.
