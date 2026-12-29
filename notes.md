# Notes

## Top priority: model correctness at optimisation levels 0, 1 and 2

- [ ] Fix all inference and training issues across every model at each level
  before further performance tuning. Track compilation and runtime failures,
  CPU fallbacks, incorrect outputs and native gradient mismatches separately
  by model, mode and level. See the [roadmap](docs/roadmaps/next_steps.md#current-priority-model-correctness).

### Active correctness work

- [ ] **Urgent: approval pending** for the [two layout guards](docs/model-correctness.md#layout-candidate-decisions).
  AlexNet inference at levels 1 and 2 and all three level 2 CNN backward
  crashes recovered (`c12453a8`). Standard aligned builds still fail.
- [ ] **Urgent: AlexNet training** also hit SIGFPE at level 1 (`4288398c`).
  Check native backward after the layout and convolution guards.
- [ ] **Urgent: ResNet-18 224×224 training** (`763f9c74`): forward passes,
  backward exceeds the 65,535-page limit. Verify the [halo split](patches/candidates/aligned-conv-halo/README.md)
  and [weight packing](patches/candidates/aligned-sliced-packing/README.md)
  on both input filters before whole-model confirmation.
- [ ] **ResNet-18 64×64 training** (`4288398c`): parameter cosine 0.85077,
  norm ratio 0.99496. Compare levels and the 224×224 case. Possible ReLU
  amplification; defer precision changes.
- [ ] Add [TT-Crank](docs/crank.md#choose-execution) levels 1 and 2.
  Exercise upstream `CompileOption.OPT_LEVEL` on a minimal graph. Reproduce
  the reported level 1 simulator crash, verify level 2 independently and
  check emitted settings, outputs and native gradients against level 0
  before exposing the levels in Workbench.

### Deferred precision checks

- ResNet-18 32×32 level 1 training (`702d8467`): severe [direction failure](docs/optimisations.md#native-backward-diagnostics).
  Suspect BF16 amplification with two samples per channel in five final
  BatchNorm layers. Keep as an edge case; prioritise 224×224 and use
  64×64 to check sensitivity.
- Tiny CNN, Residual CNN and encoder-decoder at XLA levels 0–1 fail strict
  gradients but retain direction and magnitude. Likely BF16 rounding and
  changed ReLU masks; see the [individual results](docs/model-correctness.md#small-cnn-gradients).
- AlexNet activation divergence and singleton BatchNorm precision remain
  under review. Keep strict failures visible. See [numerical evidence and
  reopen criteria](docs/roadmaps/next_steps.md#deferred-numerical-issues).

## Inference optimisation

Use shared level 1 as the baseline. Keep routine training performance sweeps paused.
See the [roadmap](docs/roadmaps/next_steps.md).

- [ ] Trace avoidable layout conversions, padding and copies.
- [ ] Isolate attention and GELU fusion; recover missing level 2 Transformer timings.
- [ ] Confirm passing candidates with single-worker traces before Tune.
- [ ] Separate ResNet-18 study: await approval.
