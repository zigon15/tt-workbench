# Notes

## Top priority: model correctness at optimisation levels 0, 1 and 2

See the [roadmap](docs/roadmaps/next_steps.md#current-priority-model-correctness)
and check [known issues](docs/known_issues.md) before adding work.

### TT-Crank

- [ ] **Urgent: compiled level 0** (`d317cfad`, [failure map](docs/model-correctness.md#tt-crank-results)).
  Encoder-decoder fails both modes on spatial `aten.index.Tensor`. Training
  also needs convolution backward (Tiny and Residual CNN), GELU backward
  `erf` (Transformer and ViT), training BatchNorm (ResNet-18) and actual
  max-pool indices (AlexNet). Keep fallback detection strict.
- [ ] Add [TT-Crank](docs/crank.md#choose-execution) levels 1 and 2.
  Exercise upstream `CompileOption.OPT_LEVEL` on a minimal graph. Reproduce
  the reported level 1 simulator crash, verify level 2 independently and
  check emitted settings, outputs and native gradients against level 0
  before exposing the levels in Workbench.

## Inference optimisation

Use shared level 1 as the baseline. Keep routine training performance sweeps paused.
See the [roadmap](docs/roadmaps/next_steps.md).

- [ ] Trace avoidable layout conversions, padding and copies.
- [ ] Isolate attention and GELU fusion; recover missing level 2 Transformer timings.
- [ ] Confirm passing candidates with single-worker traces before Tune.
- [ ] Separate ResNet-18 study: await approval.
