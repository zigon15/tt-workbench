"""Capture Dynamo and AOTAutograd provenance at the compiler boundaries."""

import operator
import re
import time

import torch
from functorch.compile import make_boxed_func
from torch._dynamo.backends.common import aot_autograd

from tt_trace.artifacts import append, save

from .probes import ReluProbes
from .tensors import tensor_specs


def module_path(meta):
    stack = meta.get("nn_module_stack") or meta.get("fwd_nn_module_stack")
    if not stack:
        return None
    name = list(stack.values())[-1][0]
    # Some Dynamo versions spell Sequential indices as nested getattr calls.
    while name.startswith("getattr("):
        normalized = re.sub(r"getattr\(([^()]+), '(\d+)'\)", r"\1.\2", name)
        if normalized == name:
            break
        name = normalized
    return name.removeprefix("L['self'].")


def pointwise_backward(
    dy,
    x,
    weight,
    bias_sizes,
    stride,
    padding,
    dilation,
    transposed,
    output_padding,
    groups,
    output_mask,
):
    """Opt-in AOT decomposition for the exact bias-free, batch-one fixtures."""
    if not (
        x.ndim == 4
        and x.shape[0] == 1
        and weight.shape[2:] == (1, 1)
        and list(stride) == [1, 1]
        and list(padding) == [0, 0]
        and groups == 1
        and list(dilation) == [1, 1]
        and not transposed
        and not any(output_padding)
        and list(output_mask) == [True, True, False]
    ):
        raise ValueError("matmul backward only supports batch-one, ungrouped, bias-free 1x1")
    # y = W @ x with space flattened into the second dimension.
    dout = dy.reshape(weight.shape[0], -1)
    w = weight.reshape(weight.shape[0], weight.shape[1])
    dx = torch.mm(w.t(), dout).reshape(x.shape)
    dw = torch.mm(dout, x.reshape(weight.shape[1], -1).t()).reshape(weight.shape)
    return dx, dw, None


def gradient_role(node, pointwise):
    def transpose(argument):
        return argument.target == torch.ops.aten.t.default or (
            argument.target == torch.ops.aten.permute.default and list(argument.args[1]) == [1, 0]
        )

    if pointwise and node.target == torch.ops.aten.mm.default:
        if transpose(node.args[0]):
            return "input_gradient"
        if transpose(node.args[1]):
            return "weight_gradient"
    if node.target is operator.getitem and "convolution_backward" in str(node.args[0].target):
        return {0: "input_gradient", 1: "weight_gradient", 2: "bias_gradient"}.get(node.args[1])
    if "convolution_backward" in str(node.target):
        return "joint_convolution_backward"
    return None


class Graphs:
    def __init__(self, run, pointwise=False, probe_relu=None):
        self.run = run
        self.files = run / "graphs"
        self.step = 0
        self.fx = {}
        self.origins = {}
        self.counts = {}
        self.pointwise = pointwise
        self.probes = ReluProbes(probe_relu) if probe_relu else None
        self.batchnorm = None

    def capture(self, gm, phase):
        number = self.counts.get(phase, 0)
        self.counts[phase] = number + 1
        key = phase if number == 0 else f"{phase}_{number}"
        rows = {}
        for n in gm.graph.nodes:
            meta = n.meta
            seq = meta.get("seq_nr")
            source = meta.get("source_fn_stack") or meta.get("fwd_source_fn_stack")
            origin = self.origins.get(seq) if phase.endswith("backward") else None
            fx = self.fx.get(source[-1][0]) if source else None
            if phase == "fx":
                fx = None
            parent = origin or fx or {}
            trace = meta.get("stack_trace") or parent.get("source")
            row = {
                "id": f"{key}:{n.name}",
                "name": n.name,
                "op": n.op,
                "target": str(n.target),
                "inputs": [f"{key}:{i.name}" for i in n.all_input_nodes],
                "module": module_path(meta) or parent.get("module"),
                "source": trace,
                "sequence": seq,
                "role": gradient_role(n, self.pointwise),
                "fx": fx["id"] if fx else parent.get("fx"),
                "forward": origin["id"] if origin else None,
                "result": tensor_specs(meta.get("val", meta.get("example_value"))),
            }
            rows[n.name] = row
            if phase == "fx" and source and n.op.startswith("call_"):
                # Dynamo can rename an FX value after its Python assignment.
                self.fx[source[-1][0]] = row
            if phase == "forward" and seq is not None and seq >= 0 and n.op == "call_function":
                self.origins.setdefault(seq, row)
        save(self.files / f"{key}.json", {"phase": phase, "nodes": list(rows.values())})
        (self.files / f"{key}.py").write_text(gm.code)
        return key, rows

    def cpu_backend(self, gm, inputs):
        self.capture(gm, "fx")

        def compiler(phase):
            def build(module, _inputs):
                _, nodes = self.capture(module, phase)
                if self.probes:
                    # FX computes value lifetimes in the interpreter constructor.
                    # Create it after adding the extra graph outputs.
                    execute = self.probes.wrap(
                        module, nodes, phase, lambda *args: interpreter.run(*args)
                    )
                interpreter = RecordedInterpreter(module, nodes, self, phase)
                return make_boxed_func(execute if self.probes else interpreter.run)

            return build

        decompositions = {}
        if self.pointwise:
            decompositions[torch.ops.aten.convolution_backward.default] = pointwise_backward
        return aot_autograd(
            fw_compiler=compiler("forward"),
            bw_compiler=compiler("backward"),
            decompositions=decompositions,
        )(gm, inputs)

    def tt_compiler(self, original, tagged):
        # TT-XLA calls fw_compiler for both halves of AOTAutograd. The partitioner
        # can move backward-tagged operations into forward (e.g. ResNet's ReLU
        # masks). Only the backward graph takes the supplied output gradient.
        def compile_graph(gm, inputs, options, *args, **kwargs):
            phase = (
                "backward"
                if any(
                    n.op == "placeholder" and n.name.startswith("tangents_") for n in gm.graph.nodes
                )
                else "forward"
            )
            self.capture(gm, phase)
            executor = original(gm, inputs, options, *args, **kwargs)
            _, nodes = self.capture(executor.module, "tt_" + phase)
            if tagged:
                # Unique graph-local IDs travel through MetadataInterpreter, XLA,
                # MLIR locations and Tracy. Never use a shape or program hash here.
                for name in executor.node_info:
                    executor.node_info[name] = marker(nodes[name]["id"]) + executor.node_info[name]
                executor.inject_metadata = bool(executor.node_info)
            if self.probes:
                return self.probes.wrap(executor.module, nodes, phase, executor)
            return executor

        return compile_graph


def marker(node_id):
    return "TTPFX_" + node_id.replace(":", "__") + "_END|"


class RecordedInterpreter(torch.fx.Interpreter):
    """Observe actual AOT node invocations, including reuse on subsequent steps."""

    def __init__(self, module, nodes, graphs, phase):
        super().__init__(module)
        self.nodes = nodes
        self.graphs = graphs
        self.phase = phase

    def run_node(self, node):
        if not node.op.startswith("call_"):
            return super().run_node(node)
        row = self.nodes[node.name]
        with torch.profiler.record_function(f"step{self.graphs.step}/{row['id']}"):
            start = time.perf_counter_ns()
            result = super().run_node(node)
            duration = time.perf_counter_ns() - start
        append(
            self.graphs.run / "traces/cpu.jsonl",
            {
                "step": self.graphs.step,
                "phase": self.phase,
                "node": row["id"],
                "operation": row["target"],
                "host_ns": duration,
                "result": tensor_specs(result),
            },
        )
        return result
