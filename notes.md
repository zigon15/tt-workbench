# Notes

## Next checks

Hold further runs until requested. Evaluate [candidates](patches/candidates/README.md)
as [snapshot experiments](docs/campaigns.md#isolated-execution). Check each patch
independently against matched controls and strict CPU outputs and gradients.

### Correctness

- [ ] Review [both convolution promotion recommendations](docs/optimisations.md#sliced-convolution-verification).
- [ ] Isolate the remaining AlexNet gradient errors upstream of the input
  filter, starting with the intermediate classifier layers.
- [ ] [Transformer gradients](#level-2-transformer-training-failure):
  isolate the block-sharded matmul reader.
- [ ] ResNet-18: resolve projection weight types and shard compatibility.
- [ ] Isolate the singleton BatchNorm input-gradient discrepancy.
- [ ] Investigate convolution rounding and ReLU mask differences.

### Inference optimisation

Use shared level 1 as the baseline. Keep routine training sweeps paused.
See the [roadmap](docs/roadmaps/next_steps.md).

- [ ] Trace avoidable layout conversions, padding and copies.
- [ ] Isolate attention and GELU fusion; recover missing level 2 Transformer timings.
- [ ] Confirm passing candidates with single-worker traces before Tune.
- [ ] Separate ResNet-18 study: await approval.

## Level 2 Transformer training failure

Check the [saved dispatches](docs/optimisations.md#level-2-transformer-gradients)
against the smallest reproducer:

1. Run the [direct TT-NN cases](patches/candidates/README.md#transposed-matmul-diagnostic) on
   the standard build. Compare `dW = dYᵀ @ X` with interleaved, explicitly
   transposed and untransposed controls. Confirm input readback first.
2. Run the [MLP checks](benchmarks/README.md#quick-correctness-checks)
   with and without permute fusion. Verify the actual lowering and first
   divergent tensor. A passing isolated layer may have a different layout.
3. If confirmed, consider a generic `matmul-transpose-shards` candidate
   that rejects unsupported layouts during validation so the compiler can
   select an interleaved input. Verify both models with strict CPU output
   and gradient checks. Measure conversion, memory and cycle costs and
   check unaffected paths before any promotion decision.

## Future task: training layout costs

- [ ] Keep saved convolution weights and gradients compact.
- [ ] Investigate layout propagation and repeated compiler queries.

See [training prerequisites](docs/roadmaps/next_steps.md#future-opportunity-reduce-training-layout-costs).

## Future task: share one backend across TT-XLA and TT-Crank

TT-XLA still defaults to reference. [Aligned TT-XLA](docs/stack-alignment.md)
and TT-Crank already pin the same TT-MLIR, TT-Metal and TT-Sim versions,
but only TT-XLA applies the aligned standard fixes.

- [ ] Define shared backend revisions in one place. Keep separate frontend
  builds, Python environments and caches.
- [ ] Complete the [reference fix audit](docs/stack-alignment.md#fix-audit).
  Validate applicable backend fixes on both frontends and organise standard
  fixes by component under `patches/fixes/`.
- [ ] Verify matched inference and investigate outstanding CNN gradient
  discrepancies before switching defaults.
- [ ] After approval, make aligned the default for both frontends, retire
  reference from active development and remove the stack selector. Preserve
  historical pins, patch IDs, hashes and order so saved runs remain reproducible.
