# Notes

## Top priority: model correctness at optimisation levels 0, 1 and 2

- [ ] Fix all inference and training issues across every model at each level
  before further performance tuning. Track compilation and runtime failures,
  CPU fallbacks, incorrect outputs and native gradient mismatches separately
  by model, mode and level. See the [roadmap](docs/roadmaps/next_steps.md#current-priority-model-correctness).

### Active correctness work

- [ ] Check remaining [whole-model gradient failures](docs/optimisations.md#level-2-transformer-gradients)
  in Transformer and ViT after the [layer checks](docs/optimisations.md#transpose-layout-checks).

## Inference optimisation

Use shared level 1 as the baseline. Keep routine training performance sweeps paused.
See the [roadmap](docs/roadmaps/next_steps.md).

- [ ] Trace avoidable layout conversions, padding and copies.
- [ ] Isolate attention and GELU fusion; recover missing level 2 Transformer timings.
- [ ] Confirm passing candidates with single-worker traces before Tune.
- [ ] Separate ResNet-18 study: await approval.
