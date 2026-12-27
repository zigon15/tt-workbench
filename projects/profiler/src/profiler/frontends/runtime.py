"""Worker-only frontend lifecycle. Each worker opens exactly one integration."""

from collections.abc import Callable
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass

import torch

from . import selection


@dataclass(frozen=True)
class Runtime:
    device: torch.device
    sync: Callable
    backend: Callable | None = None
    fullgraph: bool = True
    observe: Callable | None = None
    readback_fence: bool = False

    def phase(self, model, step, phase, emit):
        return self.observe(model, step, phase, emit) if self.observe else nullcontext()

    def synchronize(self, results=None):
        if self.readback_fence:
            return self.sync(results()) if results else None
        self.sync()

    def prepare(self, forward):
        if self.backend is None:
            return forward
        return torch.compile(forward, backend=self.backend, fullgraph=self.fullgraph, dynamic=False)


@contextmanager
def cpu(run, graphs, execution):
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU], record_shapes=True
    ) as profile:
        yield Runtime(
            torch.device("cpu"), lambda: None, graphs.cpu_backend, execution == "compiled"
        )
    profile.export_chrome_trace(str(run / "traces/host.json"))


def open_frontend(run, cfg, graphs):
    frontend, execution = selection(cfg["backend"], cfg, cfg["precision"])
    if frontend == "pytorch":
        return cpu(run, graphs, execution)
    if frontend == "xla":
        from .xla import session
    elif frontend == "crank":
        from .crank import session
    else:
        raise ValueError(f"Unknown frontend: {frontend}")
    return session(run, cfg, graphs)
