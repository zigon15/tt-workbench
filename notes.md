# Notes

## Top priority: model correctness at optimisation levels 0, 1 and 2

See the [roadmap](docs/roadmaps/next_steps.md#current-priority-model-correctness)
and check [known issues](docs/known_issues.md) before adding work.

### TT-Crank

- [ ] **Compiled level 0:** review the [candidate decisions](docs/crank.md#candidate-decisions)
  for the eight [standard failures](docs/model-correctness.md#tt-crank-results).
  All eight execute with the candidates. Cast truncation and BF16 rounding
  affect shared TT-MLIR code.
- [ ] Isolate the [ResNet-18 gradient regression](docs/crank.md#native-training-integration)
  (`42b91d40` → `8434e53a`, level 0, 64×64, batch two, seed 7).
  The BatchNorm revision and rounding guard pass layer checks but reduce
  `layer1.1.bn2.bias.grad` cosine from 0.726 to 0.675 in the full graph.
- [ ] Extend [TT-Crank level 1 and 2 coverage](docs/roadmaps/next_steps.md#tt-crank-levels-1-and-2)
  beyond the passing Tiny MLP training checks.

## Inference optimisation

Use shared level 1 as the baseline. Keep routine training performance sweeps paused.
See the [roadmap](docs/roadmaps/next_steps.md).

- [ ] Trace avoidable layout conversions, padding and copies.
- [ ] Isolate attention and GELU fusion; recover missing level 2 Transformer timings.
- [ ] Confirm passing candidates with single-worker traces before Tune.
- [ ] Separate ResNet-18 study: await approval.
