"""Opt-in ReLU diagnostics. Keep AOTAutograd's original forward/backward contract."""

from collections import Counter
from fnmatch import fnmatchcase

import torch


def site(counts, name):
    counts[name] += 1
    return f"probe:{name}#{counts[name]}"


def eager_probes(model, pattern):
    """Record each invocation's local gradients, including reused modules and branches."""
    values = {}
    counts = Counter()

    def observe(name, inputs, output):
        key = site(counts, name)
        values[key + ":input"] = inputs[0].detach().clone()
        values[key + ":output"] = output.detach().clone()

        def gradients(grad_input, grad_output):
            values[key + ":grad_out"] = grad_output[0].detach().clone()
            values[key + ":grad_in"] = grad_input[0].detach().clone()

        output.grad_fn.register_hook(gradients)

    for name, module in model.named_modules():
        if isinstance(module, torch.nn.ReLU) and fnmatchcase(name, pattern):
            if module.inplace:
                raise ValueError("ReLU probes require out-of-place modules")
            module.register_forward_hook(
                lambda _, inputs, output, name=name: observe(name, inputs, output)
            )
    return values


class ReluProbes:
    def __init__(self, pattern):
        self.pattern = pattern
        self.sites = {}
        self.values = {}

    def wrap(self, module, rows, phase, execute):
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

        output = next(n for n in module.graph.nodes if n.op == "output")
        original = output.args[0]
        outputs = list(original)
        indices = {}
        for key, value in selected.items():
            if value not in outputs:
                outputs.append(value)
            indices[key] = outputs.index(value)
        output.args = (tuple(outputs),)
        module.recompile()

        def run(*args):
            results = execute(*args)
            self.values = {k: results[i] for k, i in indices.items()}
            return results[: len(original)]

        return run

    def collect(self):
        values, self.values = self.values, {}
        if not values:
            raise ValueError("Expected ReLU probe results from the compiled graph")
        return values
