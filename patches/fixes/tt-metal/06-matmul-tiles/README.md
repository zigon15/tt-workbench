# TT-Metal 06 · Empty matmul tiles

**Standard · reference TT-XLA.** Reject invalid matmul layouts during search.

## Problem

AlexNet level 2
layout search passed a row-major operand with `Mt = 0` to
`create_simple_matmul_program_config`, which divided by `min(per_core_M, Mt)`.
The tensor had elements, but its row-major extent contained no complete
output tile. The host crashed before device validation could reject it.

## Solution

The [TT-NN guard](06-matmul-tiles.patch) checks both output tile counts
before choosing a program. A zero count returns a validation failure so
the compiler can continue searching. Valid tiled products use the same code.

## Validation

Both `test_matmul_rejects_incomplete_output_tiles` cases
raised SIGFPE on the control. The standard build rejects the invalid
row-major inputs and computes both tiled products correctly. Run the
[AlexNet inference preset](../../../../benchmarks/presets/matmul-tiles.json)
with `--no-patches`.

## Performance

**Unmeasured · negligible risk on valid layouts.** The guard runs on the
host before dispatch. [Isolated and standard validation](../../../../docs/optimisations.md#isolated-layout-guards)
recovered AlexNet inference. The control crashed before dispatch, so no
timed comparison is available. The [training filter limit](../../../archive/candidates/large-filter-gradient/README.md)
is independent.

## Upstream status

Remove once upstream passes both cases and the preset without this guard.
