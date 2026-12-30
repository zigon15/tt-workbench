# Notes

## Top priority: model correctness at optimisation levels 0, 1 and 2

See the [roadmap](docs/roadmaps/next_steps.md#current-priority-model-correctness)
and check [known issues](docs/known_issues.md) before adding work.

### TT-Crank

- [ ] Decide on [training BatchNorm and BF16 rounding](docs/crank.md#candidate-decisions)
  together for compiled operator correctness.
- [ ] Track the [ResNet-18 gradient regression](docs/crank.md#local-batchnorm-and-relu-checks)
  separately (`42b91d40` → `8434e53a`, level 0, 64×64, batch two, seed 7).
  All 80 local BatchNorm checks pass. The stem convolution already differs
  from CPU; changed ReLU masks amplify the gradient error.
- [ ] Extend [TT-Crank level 1 and 2 coverage](docs/roadmaps/next_steps.md#tt-crank-levels-1-and-2)
  beyond the passing Tiny MLP training checks.

## Inference optimisation

Use shared level 1 as the baseline. Keep routine training performance sweeps paused.
See the [roadmap](docs/roadmaps/next_steps.md).

- [ ] Trace avoidable layout conversions, padding and copies.
- [ ] Isolate attention and GELU fusion; recover missing level 2 Transformer timings.
- [ ] Confirm passing candidates with single-worker traces before Tune.
- [ ] Separate ResNet-18 study: await approval.
