# TT-Metal 06 · Empty matmul tiles

The [TT-NN guard](06-matmul-tiles.patch) (formerly `matmul-tiles`) protects
automatic program selection before device validation. AlexNet level 2
layout search passed a row-major operand with `Mt = 0` to
`create_simple_matmul_program_config`, which divided by `min(per_core_M, Mt)`.
Rejecting zero M or N tile counts lets the compiler discard that layout.
No optional dependencies. Reference stack only.

**Regression:** Both `test_matmul_rejects_incomplete_output_tiles` cases
raised SIGFPE on the control. The standard build rejects the invalid
row-major inputs and computes both tiled products correctly. Run the
[AlexNet inference preset](../../../../benchmarks/presets/matmul-tiles.json)
with `--no-patches`. Remove once upstream passes both cases and the preset
without this guard.

**Performance:** [Isolated and standard validation](../../../../docs/optimisations.md#isolated-layout-guards)
recovered AlexNet inference. The control crashed before dispatch, so no
timed comparison is available. The [training filter limit](../../../archive/candidates/large-filter-gradient/README.md)
is independent.
