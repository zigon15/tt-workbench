# Candidate patches

Develop opt-in candidates here and use `--experiment` for matched controls. See the [lifecycle](../README.md#lifecycle) and [targeted checks](../../benchmarks/README.md#quick-correctness-checks).

## Crank performance candidates

Untested, independent `--candidate` sets for the standard aligned TT-Crank build:

- [Spatial embedding](crank-spatial-embedding/README.md) — share nearest-neighbour indices across channels.
- [Parameter tiling](crank-parameter-tiling/README.md) — prepare static linear parameters on the host.
- [Pool flatten](crank-pool-flatten/README.md) — combine spatial axes before transposing pooled features.

## Native replacements

Each replacement starts with `00-restore-base.patch` because isolated builds copy the standard stack. This removes the matching workaround and its embedded tests in the private copy. `01-*.patch` supplies the independent replacement. Select the whole set. Both diffs travel with saved suites. The standard manifest and installed stack are unchanged.

[Workbench tests](../../tests/test_native_replacements.py) confirmed selection and exact source-tree equivalence to omitting the seven replaced fixes at the aligned pins. Clang syntax checks passed for eight TT-Metal host sources and three TT-MLIR sources with regenerated operation declarations. The four XLA candidates built together and passed the Blackhole smoke test. See [combined verification and timing](../../docs/optimisations.md#native-kernel-candidates) for three small models and two isolated input filters. The five backend sets are eligible on both frontends. The Crank build and execution of these optional sets remain unverified. Scatter has offline checks only.

| Candidate | Frontend | Replaces |
|---|---|---|
| [crank-native-scatter](crank-native-scatter/README.md) | Both | Split-row output rejection |
| [aligned-native-matmul](aligned-native-matmul/README.md) | Both | Four sharded transpose guards |
| [aligned-native-halo](aligned-native-halo/README.md) | Both | Geometry-only batch splitting; requires the [verified simulator grid](aligned-native-halo/README.md#level-0-grid-validation) |
| [aligned-segmented-halo](aligned-segmented-halo/README.md) | Both | Adds per-image TT-NN gathers to `aligned-native-halo` |
| [aligned-native-readback](aligned-native-readback/README.md) | Both | Mandatory tiled DRAM copy for unaligned readback |

## Instrumentation

- [Memory occupancy](memory-occupancy/README.md) — optional Blackhole TT-Metal profiler instrumentation for dispatch-local memory reservations.
- [Data residency](data-residency/README.md) — NoC addresses and circular buffer events.

Use `--candidate SET` in an [isolated build](../README.md#isolated-builds). Follow the [patch decision rules](../../AGENTS.md#patch-decisions). See the [standard fixes](../fixes/README.md), [retired experiments](../archive/README.md).
