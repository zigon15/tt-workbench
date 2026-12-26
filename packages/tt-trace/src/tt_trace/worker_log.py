"""Recover TT-Metal mesh identities and execution errors from the worker log."""

import re
from dataclasses import dataclass, field


@dataclass
class WorkerLog:
    mock_meshes: set[int] = field(default_factory=set)
    error: str | None = None


def read_worker_log(run):
    result = WorkerLog()
    path = run / "logs/worker.log"
    if not path.is_file():
        return result

    mock = awaiting_mesh = False
    with path.open(errors="replace") as stream:
        for line in stream:
            # The compiler can create several temporary meshes on the same PCIe
            # slot as TT-Sim. Only trust IDs logged during mock initialization.
            if "Skipping host-side CQ initialization for mock devices" in line:
                mock = awaiting_mesh = True
            elif "Skipping fabric teardown" in line or "Closing user mode device" in line:
                mock = awaiting_mesh = False
            elif awaiting_mesh and (match := re.search(r"program cache on MeshDevice (\d+)", line)):
                result.mock_meshes.add(int(match[1]))
                awaiting_mesh = False

            if line.startswith("LLVM ERROR:") or re.match(r"^\[\d+\] ERROR:", line):
                result.error = line.strip()
            elif "TT_FATAL:" in line and not mock:
                result.error = line[line.index("TT_FATAL:") :].strip()
            # PJRT wraps a native exception in a generic XLA status error.
            elif re.match(r"^[\w.]+(?:Error|Exception):", line) and not (
                result.error and "Bad StatusOr access:" in line
            ):
                result.error = line.strip()
    return result


def refresh_failure(meta, log):
    """Correct older manifests that stored the first compiler diagnostic."""
    if (
        log.error
        and meta.get("status") == "failed"
        and (meta.get("error") or "").startswith("TT_FATAL:")
        and not meta.get("cancelled")
    ):
        meta["error"] = log.error
