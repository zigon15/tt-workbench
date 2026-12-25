"""Per-operation values derived from logical shapes and recorded device traffic."""

import math
import re

from .data import short_op


def compute_ops(event, tensors):
    """Estimate logical work, counting two operations per multiply-accumulate."""
    op = short_op(event["operation"])
    attrs = event.get("attributes") or {}
    if op.startswith(("ReshapeView", "Tilize", "Untilize")) or op in {
        "Permute",
        "Move",
        "InterleavedToSharded",
        "Halo",
        "Copy",
        "detach",
        "view",
        "t",
        "getitem",
    }:
        return 0
    inputs = [t.shape for t in tensors if t.label.startswith("Input")]
    outputs = [t.shape for t in tensors if t.label.startswith("Output")]
    if not outputs:
        return None
    elements = math.prod(outputs[0])
    if op in ("Matmul", "mm", "bmm", "matmul"):
        if len(inputs) < 2 or min(map(len, (*inputs[:2], outputs[0]))) < 2:
            return None
        m, k = inputs[0][-2:]
        k2, n = inputs[1][-2:]
        if str(attrs.get("transpose_a")).lower() == "true":
            m, k = k, m
        if str(attrs.get("transpose_b")).lower() == "true":
            k2, n = n, k2
        if k != k2 or outputs[0][-2:] != (m, n):
            return None
        return 2 * elements * k
    if op == "Conv2d" and len(inputs) >= 2 and str(attrs.get("groups")) == "1":
        # TT-NN flattens ungrouped filters to [1, 1, KH * KW * Cin, Cout].
        # The activation can already contain halos and padded channels.
        weight = inputs[1]
        if (
            len(weight) == len(outputs[0]) == 4
            and weight[:2] == (1, 1)
            and weight[-1] == outputs[0][-1]
            and str(weight[-1]) == str(attrs.get("output_channels"))
        ):
            return 2 * elements * weight[-2]
    if op in ("convolution", "convolution_backward"):
        backward = op == "convolution_backward"
        weight_index = 2 if backward else 1
        if len(inputs) <= weight_index:
            return None
        weight = inputs[weight_index]
        result = inputs[0] if backward else outputs[0]
        if len(weight) < 3 or len(result) != len(weight) or result[1] != weight[0]:
            return None
        # Each requested input or weight gradient performs one convolution's work.
        passes = sum(shape in (inputs[1], weight) for shape in outputs) if backward else 1
        if passes:
            return passes * 2 * math.prod(result) * math.prod(weight[1:])
    if op in ("relu", "threshold_backward", "add", "sub", "mul", "div", "where"):
        return elements
    if op == "Unary":
        chain = re.findall(r"UnaryOpType::(\w+)", str(attrs.get("op_chain", "")))
        if chain and all(fn in ("RELU", "ABS", "NEG") for fn in chain):
            return elements * len(chain)
    if op == "BinaryNg" and attrs.get("binary_op_type") in {
        "BinaryOpType::GE",
        "BinaryOpType::ADD",
        "BinaryOpType::SUB",
        "BinaryOpType::MUL",
    }:
        return elements
    if op == "Ternary" and attrs.get("ternary_op_type") == "TernaryOpType::WHERE":
        return elements
    return None


def transfer_bytes(group):
    """Count recorded payload once per command, regardless of routing or fan-out."""
    if group is None:
        return None
    reads = writes = 0
    for transfer in group.transfers:
        if transfer.read:
            reads += transfer.size
        else:
            writes += transfer.size
    return reads, writes


def core_usage(chip, group):
    if not chip or not group or not group.cores:
        return None
    total = sum(kind == "Tensix" for kind in chip.tiles.values())
    used = sum(chip.tiles.get(point) == "Tensix" for point in group.cores)
    return (used, total) if total else None
