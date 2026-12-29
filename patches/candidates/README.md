# Candidate correctness fixes

Develop opt-in fixes here and use `--experiment` for matched controls. See the
[lifecycle](../README.md#lifecycle) and [targeted checks](../../benchmarks/README.md#quick-correctness-checks).

No active candidate sets. The transposed matmul test below is a diagnostic.

Use `--candidate SET` in an [isolated build](../README.md#isolated-builds).
Follow the [patch decision rules](../../AGENTS.md#patch-decisions).
See the [standard fixes](../fixes/README.md),
[retired experiments](../archive/README.md) and [original CNN manifest](aligned-cnn/README.md).

## Transposed matmul diagnostic

The [transposed matmul regression](test_matmul_transpose_shards.py) is a
standalone test for the [level 2 training failure](../../docs/optimisations.md#level-2-transformer-gradients).
Host pytest checks the exact BF16 oracle. For device checks, mount the file
in the reference TT-Metal `tests/ttnn/unit_tests/operations/matmul/` directory
in a disposable container with the Blackhole simulator and standard build.
Set `TEST_TTNN_TRANSPOSE=1` and run the mounted file with `pytest -k mcast_left_operand`
to use TT-Metal's `device` fixture. No optional patch is required.
