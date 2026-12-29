"""Opt-in activation diagnostics. Keep AOTAutograd's original I/O contract."""

from collections import Counter
from fnmatch import fnmatchcase

import torch


def site(counts, name):
    counts[name] += 1
    return f"probe:{name}#{counts[name]}"


def eager_probes(model, pattern, batchnorm=None):
    """Record each invocation's local gradients, including reused modules and branches."""
    values = {}
    counts = Counter()

    def observe(name, inputs, output, *, norm):
        key = site(counts, name)
        if norm:
            if counts[name] != 1:
                raise ValueError(f"BatchNorm probes require a single call per module: {name}")
            key = f"batchnorm:{name}"
        values[key + ":input"] = inputs[0].detach().clone()
        values[key + ":output"] = output.detach().clone()

        def gradients(grad_input, grad_output):
            values[key + ":grad_out"] = grad_output[0].detach().clone()
            values[key + ":grad_in"] = grad_input[0].detach().clone()

        output.grad_fn.register_hook(gradients)

    for name, module in model.named_modules():
        norm = isinstance(module, torch.nn.BatchNorm2d)
        if norm and batchnorm and fnmatchcase(name, batchnorm):
            if not module.affine:
                raise ValueError("BatchNorm probes require affine parameters")
        elif isinstance(module, torch.nn.ReLU) and pattern and fnmatchcase(name, pattern):
            if module.inplace:
                raise ValueError("ReLU probes require out-of-place modules")
        else:
            continue
        module.register_forward_hook(
            lambda _, inputs, output, name=name, norm=norm: observe(name, inputs, output, norm=norm)
        )
    return values


def expose(module, rows, phase, observers, execute):
    """Return extra graph values to the observer, preserving the caller's output slots."""
    output = next(n for n in module.graph.nodes if n.op == "output")
    original = output.args[0]
    outputs = list(original)
    indices = []
    for observer in observers:
        for key, value in observer.select(module, rows, phase).items():
            if value not in outputs:
                outputs.append(value)
            indices.append((observer, key, outputs.index(value)))
    output.args = (tuple(outputs),)
    module.recompile()

    def run(*args):
        results = execute(*args)
        for observer, key, i in indices:
            observer.values[key] = results[i]
        return results[: len(original)]

    return run


class BatchNormProbes:
    """Observe single-use affine BatchNorm2d boundaries in the decomposed AOT graph."""

    def __init__(self, model, pattern):
        self.eps = {
            name: layer.eps
            for name, layer in model.named_modules()
            if isinstance(layer, torch.nn.BatchNorm2d) and fnmatchcase(name, pattern)
        }
        if not self.eps:
            raise ValueError(f"No BatchNorm modules matched {pattern!r}")
        counts = Counter(id(p) for _, p in model.named_parameters(remove_duplicate=False))
        for name in self.eps:
            layer = model.get_submodule(name)
            if not layer.affine or any(counts[id(p)] != 1 for p in layer.parameters()):
                raise ValueError("BatchNorm probes require independent affine parameters")
        self.values = {}

    def select(self, module, rows, phase):
        def activation(node):
            value = node.meta.get("val")
            return (
                isinstance(value, torch.Tensor)
                and value.ndim == 4
                and value.dtype == torch.bfloat16
            )

        selected = {}
        for name in self.eps:
            nodes = {
                n
                for n in module.graph.nodes
                if n.op == "call_function" and rows[n.name]["module"] == (name or "L['fn']")
            }
            # In backward, saved forward tensors are also placeholders. Only
            # tangent placeholders carry an incoming gradient.
            inputs = {
                arg
                for node in nodes
                for arg in node.all_input_nodes
                if arg not in nodes
                and activation(arg)
                and (
                    phase == "forward"
                    or arg.op != "placeholder"
                    or arg.name.startswith("tangents_")
                )
            }
            outputs = {
                node
                for node in nodes
                if activation(node) and any(user not in nodes for user in node.users)
            }
            if len(inputs) != 1 or len(outputs) != 1:
                raise ValueError(
                    f"Ambiguous BatchNorm {phase} boundary for {name!r}: "
                    f"{len(inputs)} inputs, {len(outputs)} outputs"
                )
            before, after = ("input", "output") if phase == "forward" else ("grad_out", "grad_in")
            selected[f"batchnorm:{name}:{before}"] = inputs.pop()
            selected[f"batchnorm:{name}:{after}"] = outputs.pop()
        return selected

    def collect(self):
        values = self.values.copy()
        self.values.clear()
        if not values:
            raise ValueError("Missing compiled BatchNorm probe values")
        return values


class ReluProbes:
    def __init__(self, pattern):
        self.pattern = pattern
        self.sites = {}
        self.values = {}

    def wrap(self, module, rows, phase, execute):
        return expose(module, rows, phase, [self], execute)

    def select(self, module, rows, phase):
        """Expose existing FX values as extra outputs, stripping them before autograd."""
        counts = Counter()
        selected = {}
        if phase == "forward":
            self.sites.clear()
        for node in module.graph.nodes:
            if node.op != "call_function":
                continue
            row = rows[node.name]
            seq = row["sequence"]
            name = row["module"]
            if phase == "forward":
                if node.target != torch.ops.aten.relu.default or not name:
                    continue
                if not fnmatchcase(name, self.pattern):
                    continue
                if seq is None or seq < 0 or seq in self.sites:
                    raise ValueError(f"Ambiguous ReLU origin: {name}")
                key = self.sites[seq] = site(counts, name)
                selected[key + ":input"] = node.args[0]
                selected[key + ":output"] = node
            elif seq in self.sites:
                key = self.sites[seq]
                if node.target == torch.ops.aten.threshold_backward.default:
                    upstream = node.args[0]
                elif node.target == torch.ops.aten.where.self:
                    # TT-XLA decomposes threshold_backward into where(x <= 0, 0, dy).
                    upstream = node.args[2]
                else:
                    continue
                if key + ":grad_in" in selected:
                    raise ValueError(f"Ambiguous ReLU backward: {key}")
                selected[key + ":grad_out"] = upstream
                selected[key + ":grad_in"] = node
        if not selected or len(selected) != 2 * len(self.sites):
            raise ValueError(f"Cannot identify all {phase} ReLU probes for {self.pattern!r}")

        return selected

    def collect(self):
        values = self.values.copy()
        self.values.clear()
        if not values:
            raise ValueError("Expected ReLU probe results from the compiled graph")
        return values
