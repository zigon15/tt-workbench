# Candidate correctness fixes

No active candidates. See the [aligned standard series](../fixes/aligned/README.md),
[retired experiments](../archive/README.md) and [original CNN manifest](aligned-cnn/README.md).

The [transposed matmul regression](test_matmul_transpose_shards.py) is a
standalone test for the [level 2 training failure](../../docs/roadmaps/notes.md#level-2-transformer-training-failure).
Host pytest checks the exact BF16 oracle. For device checks, mount the file
in the reference TT-Metal `tests/ttnn/unit_tests/operations/matmul/` directory
in a disposable container with the Blackhole simulator and standard build.
Set `TEST_TTNN_TRANSPOSE=1` and run the mounted file with `pytest -k mcast_left_operand`
to use TT-Metal's `device` fixture. No optional patch is required.

Use `--candidate SET` in an [isolated build](../README.md#isolated-builds).
Use [matched validation](../../benchmarks/README.md#campaigns)
on affected workloads and follow the [patch decision rules](../../AGENTS.md#patch-decisions).
Keep candidates opt-in until the user approves a change.
