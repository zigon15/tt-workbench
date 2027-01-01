# Historical fix evidence

These files preserve patch bytes, embedded tests and investigation notes cited by older captures. They are outside the [standard series](../../fixes/series.json) and cannot be selected for new builds. The previous TT-XLA stack has no installation or execution path in Workbench. Its recorded measurements and traces remain available offline.

The [fix audit](../../../docs/stack-alignment.md#fix-audit) explains why the source-only PyTorch/XLA change, convolution arithmetic, Tracy startup, residual and shard grid fixes are absent from the current build. Earlier versions of the batch mean, SDPA, padding and reduction fixes share historical IDs with their current implementations; the recorded hashes distinguish them.
