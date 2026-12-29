# Notes

## Top priority: model correctness at optimisation levels 0, 1 and 2

- [ ] Fix all inference and training issues across every model at each level
  before further performance tuning. Track compilation and runtime failures,
  CPU fallbacks, incorrect outputs and native gradient mismatches separately
  by model, mode and level. See the [roadmap](docs/roadmaps/next_steps.md#current-priority-model-correctness).

### Active correctness work

- [ ] **Urgent: approval pending** for the [two layout guards](docs/model-correctness.md#layout-candidate-decisions)
  and [two convolution fixes](docs/model-correctness.md#convolution-candidate-decisions).
  All eight standard XLA execution failures recovered in candidate checks
  (`c12453a8`, `077d3928`). Standard aligned builds still fail.
- [ ] **Urgent: ResNet-18 training direction.** The [four candidates](docs/optimisations.md#aligned-input-filters)
  recover the 224×224 page overflow but parameter cosine is 0.9074 and
  worst tensor 0.8309 (`077d3928`). At 64×64 [all levels](docs/model-correctness.md#resnet-18-resolution-checks)
  fail direction (0.811–0.854). Check where activations and gradients diverge;
  defer expensive rounding changes.
- [ ] **Urgent: AlexNet training direction.** Levels 1 and 2 now complete
  on the candidates. [First filter cosine](docs/model-correctness.md#alexnet-training)
  is 0.915–0.953 across levels despite 0.999961 in isolation. Inspect the
  hidden classifier gradients before attributing this to the filter.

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

### Deferred precision checks

- ResNet-18 32×32 level 1 training (`702d8467`): severe [direction failure](docs/optimisations.md#native-backward-diagnostics).
  Suspect BF16 amplification with two samples per channel in five final
  BatchNorm layers. Keep as an edge case; prioritise larger inputs.
- Tiny CNN, Residual CNN and encoder-decoder at XLA levels 0–1 fail strict
  gradients but retain direction and magnitude. Likely BF16 rounding and
  changed ReLU masks; see the [individual results](docs/model-correctness.md#small-cnn-gradients).
- The isolated input filters retain identical strict errors on independent
  row-major paths. Defer likely BF16 partial-sum and singleton BatchNorm
  precision work. Keep strict failures visible. See [numerical evidence and
  reopen criteria](docs/roadmaps/next_steps.md#deferred-numerical-issues).

## Inference optimisation

Use shared level 1 as the baseline. Keep routine training performance sweeps paused.
See the [roadmap](docs/roadmaps/next_steps.md).

- [ ] Trace avoidable layout conversions, padding and copies.
- [ ] Isolate attention and GELU fusion; recover missing level 2 Transformer timings.
- [ ] Confirm passing candidates with single-worker traces before Tune.
- [ ] Separate ResNet-18 study: await approval.
