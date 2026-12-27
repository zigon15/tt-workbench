# Performance patch sets

The **standard build** uses the installed TT stack with the correctness
fixes applied by [bootstrap](../fixes/README.md). Select it with `--no-patches`.
Candidate fixes stay here only while being validated on isolated builds.

With `--patch SET`, the TT-Sim suite runner applies the selected performance
patches to an isolated copy of the standard build. All models and variants
in the suite share this **patched build**. The installed sources stay unchanged.

With a clean TT stack, run:

```sh
uv run tt-profile suite --models tiny_cnn resnet18 --backend ttsim --patch fp32-reload
```

`fp32-reload` tests full-precision partial reloads in bias-free, multi-block
Blackhole convolutions. It is experimental and does not establish a speedup.

## ResNet-18 experiments

`compiler-controls` exposes existing TT-MLIR controls through the patched
TT-XLA plugin. The profiler sets the convolution policy in the isolated worker
so the compiler's operation model and TT-NN execution use the same settings.
Use a control row with all overrides omitted to test the patched build itself.
The [sweep workflow](../../docs/profile-capture.md#search-compiler-settings)
keeps these experiments separate from the standard build search.

### Phase 4

`phase4-controls` extends `compiler-controls` in the same patched build.
P7 combines full inner dimension with buffering. P8 exposes block heights
and width divisors. P9 controls split readers on height shards. P10 ranks
legal sharded layouts per convolution, retaining the original ordering for
ties. `auto-grid` estimates BF16 HiFi4 tile work plus reshard cost; the
estimate is only a ranking heuristic. P11 varies the optimizer beam width.
P12 uses the Workbench `--nhwc-input` option without a compiler patch. P13
tests skipping halo buffer reallocation. The existing TT-NN operations and
TT-MLIR legality checks remain in use. No custom fused halo kernel is added.

```bash
uv run tt-profile suite --config investigation/resnet18-inference.json \
  --compiler-sweep convolution --patch compiler-controls --patch phase4-controls
```

Run these with the [matched suite presets](../../investigation/README.md#capture-and-compare).
These are independent experiments; verify the generated graph as well as timing.

| Set | Change and expected trace signature |
|---|---|
| `p1-nhwc` | Express 4D inference normalization as channel-wise scale and offset, and run ReLU and residual adds on flattened NHWC rows. Look for cancellation of inverse permutations. |
| `p2-bn-fold` | Fold single-use Conv2d + inference BatchNorm into weight and bias expressions for constant evaluation. Check for removal of standalone BatchNorm. The seeded model starts with unit variance and scale, zero mean and bias. |
| `p2-residual-guard` | Candidate correctness fix. Test alone with [native folding](../../investigation/README.md#validate-the-residual-guard). Keep input-dependent 1×1 residuals out of convolution bias preparation. |
| `layout-safety` | [Opt-in correctness candidates](layout-safety/README.md) for invalid matmul tile counts, gradient readback and reshard grid validation. |
| `p3-activation-fusion` | Enable the existing TTNN elementwise activation fusion pass for residual additions. Try with P2 to expose additional Conv2d + ReLU pairs. |
| `p4-l1-residency` | Prefer legal, already-sharded L1 inputs with sharded L1 outputs on convolution, add and ReLU edges. Check reshard counts and payload. |
| `p5-compact-gradients` | For terminal convolution gradients shaped as a matrix followed by a reshape and a `[3,0,1,2]` permutation, transpose the matrix and restore OIHW in row-major format. Check returned gradients and padding. Leaves BatchNorm state unchanged. |
| `p6-split-k` | For wide 1×1 feature maps with 1×1 or centred 3×3 filters, split the channel reduction into four batched matrix products. Check dispatch count, fidelity and core participation on 32×32 inputs. |

The scope is narrower than the original proposals: P1 relies on compiler
cancellation, P2 covers inference, P4 is a placement preference and P6
targets a subset of low-parallelism layers. There is no global sharding
cost model. A changed graph alone is insufficient evidence of a speedup.

## Adding a set

To add a set, put Git diffs under `<set>/<repo>/NN-description.patch`.
Use repository-relative paths (`git diff` format). Targets are `tt-metal`,
`tt-mlir`, `tt-xla` and `ttsim`. Use letters, digits, `.`, `_` and `-` in
names, starting with a letter or digit. The runner applies sets in selection
order and files in filename order within each repository. Only run trusted code.

The first patched build copies sources and build objects to
`output/cache/performance/` using GNU `cp` with copy-on-write where supported.
Later suites can reuse a cached build when its inputs and patch hashes match.
Allow space for a full stack per distinct build on other filesystems. After
all jobs finish, unused cache directories can be removed. Saved suites keep
their own patch copies.
See the [comparison workflow](../../docs/profile-capture.md#test-performance-patches).
