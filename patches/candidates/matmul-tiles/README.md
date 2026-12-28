# Reject empty matmul tiles

The [TT-NN guard and regression](tt-metal/01-reject-empty-matmul-tiles.patch)
target the reference TT-Metal pin. During AlexNet level 2 layout search,
`create_simple_matmul_program_config` divided by `min(per_core_M, Mt)` with
`Mt = 0` before device validation. The saved inference TTIR reproduced
SIGFPE. Rejecting zero M or N tile counts lets the compiler discard the
invalid layout. No other candidate is required.

**Validation:** On Blackhole TT-Sim both cases in
`test_matmul_rejects_incomplete_output_tiles` raised SIGFPE on the control.
The guard rejected both row-major inputs and computed the corresponding
tiled products correctly. [Combined checks](../layout-safety.md#validation)
passed inference; training hit a separate filter limit. Use the
[inference preset](../../../benchmarks/presets/matmul-tiles.json) with
`--no-patches` and then `--candidate matmul-tiles`.

**Performance:** No timed baseline for the crashed control. Retire when
upstream safely rejects both layouts and passes AlexNet inference unaided.
