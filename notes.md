# Notes

## Top priority: model correctness at optimisation levels 0, 1 and 2

- [ ] Fix all inference and training issues across every model at each level
  before further performance tuning. Track compilation and runtime failures,
  CPU fallbacks, incorrect outputs and native gradient mismatches separately
  by model, mode and level. See the [roadmap](docs/roadmaps/next_steps.md#current-priority-model-correctness).

### Active correctness work

- [ ] **Urgent: ResNet-18 training direction.** Aligned TT-XLA 32×32 level 1,
  seed 7 (`702d8467`): backward completes without fallback, but output cosine
  is 0.82178 and parameter cosine 0.12948 (norm ratio 0.98667, 41.91% sign
  disagreement). Locate the first forward divergence and check the worst
  gradient, `bn1.bias.grad` (cosine −0.20829), across resolutions.
- [ ] Add [TT-Crank](docs/crank.md#choose-execution) levels 1 and 2.
  Reproduce the upstream level 1 simulator crash on a minimal graph, verify
  level 2 independently and check emitted settings, outputs and native
  gradients against level 0 before enabling either option.

- [ ] Check remaining [whole-model gradient failures](docs/optimisations.md#level-2-transformer-gradients)
  in Transformer and ViT after the [layer checks](docs/optimisations.md#transpose-layout-checks).

### Deferred precision checks

Likely BF16 rounding and changed ReLU masks in Tiny CNN, encoder-decoder
and isolated residual blocks; AlexNet activation divergence and singleton
BatchNorm precision remain under review. Keep strict failures visible.
See [numerical evidence and reopen criteria](docs/roadmaps/next_steps.md#deferred-numerical-issues).

## Inference optimisation

Use shared level 1 as the baseline. Keep routine training performance sweeps paused.
See the [roadmap](docs/roadmaps/next_steps.md).

- [ ] Trace avoidable layout conversions, padding and copies.
- [ ] Isolate attention and GELU fusion; recover missing level 2 Transformer timings.
- [ ] Confirm passing candidates with single-worker traces before Tune.
- [ ] Separate ResNet-18 study: await approval.
