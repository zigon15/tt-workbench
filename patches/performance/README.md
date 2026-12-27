# Performance patch sets

The TT-Sim suite runner applies these optional changes on top of the
bootstrapped sources. Every model and variant uses one private build.

With a clean TT stack, run:

```sh
uv run tt-profile suite --models tiny_cnn resnet18 --backend ttsim --patch fp32-reload
```

`fp32-reload` tests full-precision partial reloads in bias-free, multi-block
Blackhole convolutions. It is experimental and does not establish a speedup.

## Adding a set

To add a set, put Git diffs under `<set>/<repo>/NN-description.patch`.
Use repository-relative paths (`git diff` format). Targets are `tt-metal`,
`tt-mlir`, `tt-xla` and `ttsim`. Use letters, digits, `.`, `_` and `-` in
names, starting with a letter or digit. The runner applies sets in selection
order and files in filename order within each repository. Only run trusted code.

The first build copies sources and build objects to `output/cache/performance/`
using GNU `cp` with copy-on-write where supported. Allow space for a full
stack per distinct build on other filesystems. After all jobs finish, unused
cache directories can be removed. Saved suites keep their own patch copies.
See the [comparison workflow](../../docs/profile-capture.md#test-performance-patches).
