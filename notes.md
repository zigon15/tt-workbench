# Notes

## Top priority: model correctness at optimisation levels 0, 1 and 2

See the [roadmap](docs/roadmaps/next_steps.md#current-priority-model-correctness)
and check [known issues](docs/known_issues.md) before adding work.

### TT-Crank

- [ ] **Level 2 encoder-decoder backward** (`f85c4f53`, 32×32, seed 7).
  [Decoder gradients match XLA](docs/model-correctness.md#direct-frontend-comparison),
  but the encoder gradients lose direction. Check the block-sharded
  scatter output and gradient routing.
- [ ] Verify [compiler mock mesh attribution](docs/model-correctness.md#compiled-crank)
  before interpreting Crank level 2 dispatch or precision counts.
- [ ] Track the [ResNet-18 gradient regression](docs/crank.md#local-batchnorm-and-relu-checks)
  separately (`42b91d40` → `8434e53a`, level 0, 64×64, batch two, seed 7).
  All 80 local BatchNorm checks pass. The stem convolution already differs
  from CPU; changed ReLU masks amplify the gradient error.
- [ ] Complete [TT-Crank level 1 and 2 coverage](docs/roadmaps/next_steps.md#tt-crank-levels-1-and-2).

## Inference optimisation

Use shared level 1 as the baseline. Keep routine training performance sweeps paused.
See the [roadmap](docs/roadmaps/next_steps.md).

- [ ] Trace avoidable layout conversions, padding and copies.
- [ ] Isolate attention and GELU fusion; recover missing level 2 Transformer timings.
- [ ] Confirm passing candidates with single-worker traces before Tune.
- [ ] Separate ResNet-18 study: await approval.

## Trace Explorer

- [ ] Investigate the offscreen TT-NPE playback test on this host.
  `test_simulated_playback_and_exports` in `projects/trace-explorer/tests/test_npe_playback.py`
  advances from cycle 60 to 61 instead of 62 at 100 cycles/s over a
  simulated 20 ms. Reproduced on `4956aba` before the history changes.
