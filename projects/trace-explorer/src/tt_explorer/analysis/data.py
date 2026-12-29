"""Read-only model for a recorded run. Never execute source or load tensor pickles."""

import re
from collections import defaultdict
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

from tt_explorer.analysis.operations import kernels, shape_text, short_op
from tt_explorer.analysis.statistics import Statistics
from tt_memory import read_locations, tensor_rows
from tt_memory.occupancy import Occupancy
from tt_trace.artifacts import METAL, READABLE_FORMATS, load, run_files, sort_key
from tt_trace.checks import read_checks, read_failure_comparisons, select_checks
from tt_trace.cycles import read_kernel_cycles
from tt_trace.layout import read_stores
from tt_trace.noc import clock_mhz, read_traffic, topology_for_run
from tt_trace.traces import (
    graph_nodes,
    lowering,
    read_trace,
    separate_mock_dispatches,
    tracy_messages,
)
from tt_trace.traffic import DEFAULT_CAPACITY

DIALECTS = {"stablehlo": "StableHLO", "ttir": "TTIR", "ttnn": "TT-NN"}


def ir_priority(site):
    # A single marker can survive on many layout conversions. Lead with the
    # compute operation and keep every matched location in the source selector.
    op = site["operation"].partition(".")[2]
    return (
        op not in {"conv2d", "convolution", "matmul", "dot_general", "relu", "maximum"},
        "runtime" not in site["file"],
    )


def run_choices(output):
    files = (file for store in read_stores(output) for file in run_files(store))
    for file in sorted(files, key=lambda p: sort_key(p.parent), reverse=True):
        try:
            meta = load(file)
            if meta.get("format") in READABLE_FORMATS:
                yield file.parent.resolve(), meta
        except (OSError, ValueError, AttributeError):
            continue  # another process may be writing a new manifest


@dataclass(frozen=True)
class Document:
    title: str
    path: str
    line: int = 0
    fallback: str = ""
    kernel: bool = False

    def read(self, run):
        root = METAL if self.kernel else run
        file = (root / self.path).resolve()
        if not file.is_relative_to(root.resolve()) or not file.is_file():
            return self.fallback or f"Source unavailable: {self.path}"
        return file.read_text(errors="replace")


@dataclass
class Stage:
    name: str
    title: str
    detail: str
    documents: list[Document]


@dataclass
class Vertex:
    key: str
    stage: Stage
    parents: list[str]
    markers: list[str]


def dependency_graph(run, file):
    """Use recorded FX inputs or MLIR SSA operands within each function."""
    vertices = []
    if file.endswith(".json"):
        graph = Path(file).stem
        stage_name = {"fx": "FX", "tt": "TT-XLA"}.get(graph.partition("_")[0], "AOTAutograd")
        if run.meta.get("frontend") == "crank" and run.meta.get("execution") == "eager":
            stage_name = "ATen"
        for node in run.nodes.values():
            if node["id"].partition(":")[0] != graph:
                continue
            title = short_op(node["target"])
            stage = run.node_stage(stage_name, [node])
            if node["op"] in ("placeholder", "output"):
                stage.title = "Input" if node["op"] == "placeholder" else "Output"
                stage.detail = node["name"]
            else:
                stage.title = node.get("module") or title
                stage.detail = title if node.get("module") else node["name"]
            vertices.append(Vertex(node["id"], stage, node["inputs"], [node["id"]]))
        return vertices
    sites = {op["line"]: op for op in run.ir if op["file"] == file}
    definitions = {}
    for line, text in enumerate(Document("", file).read(run.path).splitlines(), 1):
        if "func.func " in text:
            definitions.clear()
        if line not in sites or "=" not in text:
            continue
        site = sites[line]
        lhs, rhs = text.split("=", 1)
        operands = re.findall(r"%[\w.$-]+", rhs.partition("<{")[0])
        parents = list(dict.fromkeys(definitions[x] for x in operands if x in definitions))
        key = f"L{line}"
        for value in re.findall(r"%[\w.$-]+", lhs):
            definitions[value] = key
        title = site["operation"]
        doc = Document(f"{title} · line {line}", file, line)
        dialect = title.partition(".")[0]
        stage = Stage(DIALECTS.get(dialect, dialect), title, lhs.strip() + f"   ·   L{line}", [doc])
        vertices.append(Vertex(key, stage, parents, site["nodes"]))
    return vertices


def kernel_document(label, item):
    path = item.get("source", "")
    return Document(f"{label}  /  {Path(path).name}", path, kernel=True)


def runtime_operations(path, records):
    """Match runtime operation names by complete, ordered Tracy location sequence."""
    log = path / "logs/runtime.log"
    if not records or not log.is_file():
        return {}
    operations = {}
    count = 0
    with log.open(errors="replace") as stream:
        for line, text in enumerate(stream, 1):
            _, tag, operation = text.partition("Executing operation: ")
            if not tag:
                continue
            if count >= len(records):
                return {}
            location = records[count].get("location")
            if not location or not operation.rstrip().endswith(" " + location):
                return {}
            # Repeated origin strings are common: the sequence index identifies
            # the specific call that encloses one or more device dispatches.
            match = re.match(r'(?:(%[\w.]+)(?::\d+)?\s*=\s*)?"?([\w.]+)', operation.strip())
            if match:
                result, name = match.groups()
                doc = Document(f"{name} · runtime:{line}", "logs/runtime.log", line)
                operations[count] = Stage("TT-NN", name, result or f"@{count}", [doc])
            count += 1
    return operations if count == len(records) else {}


class Run:
    def __init__(self, path, *, link_capacity=DEFAULT_CAPACITY):
        self.path = path.resolve()
        self.link_capacity = link_capacity
        self.meta = load(self.path / "manifest.json")
        if self.meta.get("format") not in READABLE_FORMATS:
            raise ValueError("Unsupported run format")
        self.cpu = self.meta["backend"] == "cpu"
        reports = self.path / "reports"
        runtime = []
        if (reports / "events.json").exists() and (reports / "associations.json").exists():
            self.events = load(reports / "events.json")
            links = load(reports / "associations.json")
            self._recover_tensors()
            separate_mock_dispatches(self.path, self.meta, self.events, links)
            self.nodes = graph_nodes(self.path)
            if (reports / "runtime.json").is_file():
                runtime = load(reports / "runtime.json")
        else:
            self.events, runtime, links, self.nodes = read_trace(self.path, self.meta)
        self.runtime_records = runtime
        operations = runtime_operations(self.path, runtime)
        self.runtime = {}
        for i, event in enumerate(self.events):
            index = event.get("runtime_index")
            if index in operations and all(
                event.get(key) == runtime[index].get(key) for key in ("location", "step", "phase")
            ):
                self.runtime[i] = operations[index]
        self.links = defaultdict(list)
        for link in links:
            self.links[link["event_id"]].append(link)
        self.comparison = read_checks(self.path)
        self.failure_reference = None
        self.checks = self.comparison.get("tensors", [])
        memory = self.path / "traces/allocations.csv"
        mocks = self.meta.get("mock_meshes", [])
        self.pools, self.core_pools, channels = read_locations(memory, mocks)
        self.chip = None if self.cpu else topology_for_run(self.path)
        self.occupancy = Occupancy(
            self.path / "traces/metal/memory.jsonl", self.chip, mocks, self.core_pools, channels
        )
        self.traffic = read_traffic(self.path, self.chip)
        self.npe_timelines = {}
        self.npe_views = {}
        self.clock = clock_mhz(self.path)
        timing = {} if self.cpu else read_kernel_cycles(self.path)
        self.devices = {e["device"] for e in self.events if e.get("device") is not None}
        self.cycles = []
        for event in self.events:
            key = event.get("device"), event.get("dispatch_id")
            self.cycles.append(timing.get(key))
            group = self.traffic.get(key)
            if group:
                event["recorded_cores"] = len(group.cores)
                event["noc_transfers"] = len(group.transfers)
        self.tensors = [list(self._tensors(e)) for e in self.events]
        self.modules = [
            list(dict.fromkeys(a["module"] for a in self.links[e["id"]] if a.get("module")))
            for e in self.events
        ]
        self.layers = list(dict.fromkeys(m for group in self.modules for m in group))
        ir = reports / "lowering.json"
        self.ir = load(ir) if ir.exists() else lowering(self.path)
        self.by_node = defaultdict(list)
        for op in self.ir:
            for key in op["nodes"]:
                self.by_node[key].append(op)
        self._lines = {}

    @cached_property
    def matched_traffic(self):
        """Only dispatches that the viewer can reach, excluding unrelated trace files."""
        return [
            group
            for event in self.events
            if (group := self.traffic.get((event.get("device"), event.get("dispatch_id"))))
        ]

    @cached_property
    def stats(self):

        return Statistics(self)

    @cached_property
    def failure_comparisons(self):
        return read_failure_comparisons(self.path, self.meta)

    def selected_checks(self, indices=None):
        passes = None
        if indices is not None and len(indices) != len(self.events):
            passes = {(self.events[i]["step"], self.events[i]["phase"]) for i in indices}
        reference = self.failure_reference
        return select_checks(
            self.comparison,
            passes,
            reference=reference,
            changes=self.failure_comparisons.get(reference) if reference else None,
        )

    def _recover_tensors(self):
        # Older reports omit tensor metadata. Use matching raw events in memory
        # only, so opening archived results never alters the saved reports.
        raw = self.path / "traces/messages.csv"
        if self.cpu or not raw.is_file() or any("input_tensors" in e for e in self.events):
            return
        records, _ = tracy_messages(raw)
        index = {(r.get("dispatch_id"), r.get("tracy_ns")): r for r in records}
        for event in self.events:
            record = index.get((event.get("dispatch_id"), event.get("tracy_ns")), {})
            for key in ("input_tensors", "optional_input_tensors", "output_tensors"):
                event[key] = record.get(key)

    def _tensors(self, event):
        if self.cpu:
            for link in self.links[event["id"]]:
                node = self.nodes.get(link["node_id"], {})
                for i, key in enumerate(node.get("inputs", [])):
                    yield from tensor_rows(f"Input {i}", self.nodes.get(key, {}).get("result"))
            yield from tensor_rows("Output", event.get("result"))
        else:
            for label, key in (
                ("Input", "input"),
                ("Optional", "optional_input"),
                ("Output", "output"),
            ):
                yield from tensor_rows(label, event.get(f"{key}_tensors"))

    def volume(self, i, padded=False):
        sizes = [t.size(padded) for t in self.tensors[i]]
        return sum(sizes) if sizes and None not in sizes else None

    def matching(self, step=None, phase=None, layer=None, query=""):
        hits = []
        for i, e in enumerate(self.events):
            if (step is not None and e["step"] != step) or (phase and e["phase"] != phase):
                continue
            if layer and layer not in self.modules[i] and layer != e["attribution"]:
                continue
            if query:
                fields = [
                    e["operation"],
                    e.get("dispatch_id"),
                    e.get("program_hash"),
                    *self.modules[i],
                    e["attribution"],
                ]
                fields.extend(a.get("role") for a in self.links[e["id"]])
                fields.extend(k.get("name") for _, k in kernels(e))
                if (
                    query.casefold()
                    not in " ".join(str(v) for v in fields if v is not None).casefold()
                ):
                    continue
            hits.append(i)
        return hits

    def stages(self, i):
        """Group all contributing node markers, without forcing one-to-one rewrites."""
        event = self.events[i]
        links = self.links[event["id"]]
        nodes = [self.nodes[a["node_id"]] for a in links if a["node_id"] in self.nodes]
        stages = []
        if nodes:
            sources = []
            # Older runs stored every experiment in inputs/cnn.py.
            source = Path(self.meta.get("model_source", "cnn.py")).name
            for node in nodes:
                trace = node.get("source") or ""
                frames = re.findall(r'File "([^"]+)", line (\d+)', trace)
                line = next((int(n) for path, n in frames if Path(path).name == source), 0)
                label = f"{source}:{line}" if line else "Call site"
                sources.append(Document(label, f"inputs/{source}", line, trace))
            stages.append(Stage("PyTorch", " + ".join(self.modules[i]), sources[0].title, sources))
            fx = [self.nodes[n["fx"]] for n in nodes if n.get("fx") in self.nodes]
            if fx:
                stages.append(self.node_stage("FX", fx))
            if self.cpu:
                stages.append(self.node_stage("AOTAutograd", nodes))
            elif self.meta.get("frontend") == "crank":
                stages.append(self.node_stage("ATen", nodes))
            else:
                aot = [
                    self.nodes[k]
                    for n in nodes
                    if (k := n["id"].removeprefix("tt_")) in self.nodes
                    and self.nodes[k]["fx"] == n["fx"]
                    and self.nodes[k]["target"] == n["target"]
                ]
                if aot:
                    stages.append(self.node_stage("AOTAutograd", aot))
                stages.append(self.node_stage("TT-XLA", nodes))
                for dialect, name in DIALECTS.items():
                    ops = [
                        op
                        for n in nodes
                        for op in self.by_node[n["id"]]
                        if op["operation"].startswith(dialect + ".")
                    ]
                    if not ops:
                        continue
                    ops.sort(key=ir_priority)
                    titles = list(dict.fromkeys(op["operation"] for op in ops))
                    docs = [
                        Document(
                            f"{op['operation']} · {Path(op['file']).stem}:{op['line']}",
                            op["file"],
                            op["line"],
                        )
                        for op in ops
                    ]
                    title = titles[0] + (f"   +{len(titles) - 1}" if len(titles) > 1 else "")
                    stages.append(Stage(name, title, f"{len(docs)} IR sites", docs))
        else:
            detail = event.get("reason") or "Compiler-inserted argument handling"
            stages.append(
                Stage("Origin", event["attribution"].replace("_", " ").title(), detail, [])
            )
        raw = "traces/cpu.jsonl" if self.cpu else "traces/messages.csv"
        line = i + 1 if self.cpu else event.get("csv_line", 0)
        call = event.get("dispatch_id", i + 1)
        stages.append(
            Stage(
                "CPU" if self.cpu else "TT-Metal",
                short_op(event["operation"]),
                f"#{call}",
                [Document("Execution record", raw, line)],
            )
        )
        return stages

    def node_stage(self, name, nodes):
        docs = []
        for node in nodes:
            graph, value = node["id"].split(":", 1)
            path = f"graphs/{graph}.json" if name == "ATen" else f"graphs/{graph}.py"
            doc = Document(node["id"], path)
            if path not in self._lines:
                self._lines[path] = doc.read(self.path).splitlines()
            lines = self._lines[path]
            line = next(
                (
                    i
                    for i, s in enumerate(lines, 1)
                    if (
                        f'"{node["id"]}"' in s
                        if name == "ATen"
                        else s.strip().startswith(value + " =")
                    )
                ),
                0,
            )
            docs.append(Document(node["id"], path, line))
        title = " + ".join(
            n["module"] if n["op"] == "call_module" and n["module"] else short_op(n["target"])
            for n in nodes
        )
        detail = nodes[0]["name"]
        if title == detail and isinstance(nodes[0].get("result"), dict):
            detail = shape_text(nodes[0]["result"]["shape"]).replace(" × ", "×")
        return Stage(name, title, detail, docs)

    @cached_property
    def graph_files(self):
        files = []
        names = {
            "fx": "PyTorch FX",
            "forward": "AOT · Forward",
            "backward": "AOT · Backward",
            "tt_forward": "TT-XLA · Forward",
            "tt_backward": "TT-XLA · Backward",
        }
        for file in sorted(
            (self.path / "graphs").glob("*.json"), key=lambda f: (f.stem != "fx", f.name)
        ):
            files.append((names.get(file.stem, file.stem), f"graphs/{file.name}"))
        for file in sorted({op["file"] for op in self.ir}):
            files.append((Path(file).name, file))
        return files
