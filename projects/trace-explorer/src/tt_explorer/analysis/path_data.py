"""Model-to-kernel blocks shared by the Op path plots and offline reports."""

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from tt_explorer.analysis.data import DIALECTS, Stage, kernel_document
from tt_explorer.analysis.operations import kernels

MODES = {"layered": "Layered graph", "flame": "Flame graph", "timeline": "Execution timeline"}
COMPILER_STAGES = ("ATen", "FX", "AOTAutograd", "TT-XLA", "StableHLO", "TTIR", "TT-NN IR")
STAGES_ORDER = ("Model", "Pass", "PyTorch", *COMPILER_STAGES, "TT-NN", "Runtime", "TT-Metal", "CPU")


@dataclass
class Block:
    stage: Stage
    key: tuple
    start: int
    indices: list[int] = field(default_factory=list)

    @property
    def end(self):
        return self.start + len(self.indices)


def spans(name, blocks):
    """Horizontal position and width in calls, splitting flame kernel slots equally."""
    parts = Counter(b.start for b in blocks) if name == "Kernels" else {}
    offsets = Counter()
    for block in blocks:
        start, width = block.start, len(block.indices)
        if parts:
            width /= parts[block.start]
            start += offsets[block.start] * width
            offsets[block.start] += 1
        yield block, start, width


def scoped_indices(run, indices, current, scope):
    if scope == "operation":
        return [current]
    if scope == "model":
        return indices
    focus = run.events[current]
    layers = set(run.modules[current])
    result = []
    for i in indices:
        event = run.events[i]
        if (event["step"], event["phase"]) != (focus["step"], focus["phase"]):
            continue
        if layers or run.modules[i]:
            if not layers.intersection(run.modules[i]):
                continue
        elif event["attribution"] != focus["attribution"]:
            continue
        result.append(i)
    return result


def path_rows(run, indices, current, scope, mode):
    """One column per event. Only merge adjacent cells with the same ancestry."""
    selected = scoped_indices(run, indices, current, scope)
    passes = defaultdict(lambda: defaultdict(dict))
    ancestors = {}
    for i in selected:
        event = run.events[i]
        phase = (event["step"], event["phase"])
        origin = (phase, tuple(run.modules[i]), event["attribution"])
        markers = tuple(a["node_id"] for a in run.links[event["id"]])
        passes[phase][origin].setdefault(markers, []).append(i)
        ancestors[i] = origin, markers

    # Keep each pass's layers together, followed by unattributed work. Only
    # the timeline splits a layer when another dispatch intervenes.
    order = selected
    if mode != "timeline":
        order = []
        for origins in passes.values():
            for origin in sorted(origins, key=lambda key: not key[1]):
                for group in origins[origin].values():
                    order.extend(group)
    rows = defaultdict(list)

    def add(row, key, stage):
        blocks = rows[row]
        if not blocks or blocks[-1].key != key or blocks[-1].end != column:
            blocks.append(Block(stage, key, column))
        blocks[-1].indices.append(i)

    model = Stage("Model", run.meta["experiment"], "", [])
    for column, i in enumerate(order):
        event = run.events[i]
        origin, markers = ancestors[i]
        (step, phase), layers, _ = origin
        stages = run.stages(i)
        add("Model", (), model)
        label = phase.capitalize() if phase else "Outside pass"
        if step is not None:
            label = f"Step {step} · {label}"
        add("Pass", (step, phase), Stage("Pass", label, "", []))
        source = stages[0]
        if len(layers) > 1:
            source = Stage(source.name, source.title, "Shared · " + source.detail, source.documents)
        add("PyTorch", origin, source)
        for stage in stages[1:-1] if mode != "timeline" else ():
            name = stage.name
            if name == "TT-NN":
                if i in run.runtime:
                    continue
                name = "TT-NN IR"
            if stage.name in DIALECTS.values():
                names = dict.fromkeys(d.title.partition(" · ")[0] for d in stage.documents)
                stage = Stage(stage.name, " · ".join(names), stage.detail, stage.documents)
            add(name, (origin, markers, stage.title), stage)

        if not run.cpu:
            index = event.get("runtime_index")
            runtime_key = (origin, markers, index if index is not None else event["id"])
            if i in run.runtime:
                add("TT-NN", runtime_key, run.runtime[i])
            else:
                # Static TT-NN sites with the same marker are not proof that
                # any particular site launched this dispatch.
                title = f"Call {index}" if index is not None else "Unresolved"
                add("Runtime", runtime_key, Stage("Runtime", title, "", []))

        execution = stages[-1]
        add(execution.name, (i,), Stage(execution.name, execution.title, execution.detail, []))
        counts = defaultdict(int)
        for kind, kernel in kernels(event):
            doc = kernel_document(kind, kernel)
            title = Path(doc.path).stem or kernel.get("name", "Unknown")
            counts[kind] += 1
            lane = "Compute" if kind == "Compute" else "Data"
            if mode == "flame":
                lane = "Kernels"
            elif counts[kind] > 1:
                lane += f" {counts[kind]}"
            add(lane, (i, kind, counts[kind]), Stage("Kernel", title, kind, [doc]))

    lanes = sorted(rows.keys() - set(STAGES_ORDER))
    return order, {name: rows[name] for name in (*STAGES_ORDER, *lanes) if name in rows}
