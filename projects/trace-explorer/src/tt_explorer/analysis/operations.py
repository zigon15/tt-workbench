"""Operation names, tensor labels and kernel enumeration shared across analyses."""

import re


def size_text(value):
    if value is None:
        return "Unavailable"
    for unit in ("B", "KiB", "MiB", "GiB"):
        if value < 1024 or unit == "GiB":
            return f"{value:.2f}".rstrip("0").rstrip(".") + " " + unit
        value /= 1024


def shape_text(dims):
    return " × ".join(map(str, dims)) if dims else "scalar"


def short_op(name):
    name = name.removesuffix("DeviceOperation").removesuffix(".default").removeprefix("aten.")
    return re.sub(r"<built-in (?:function|method) (\w+).*?>", r"\1", name)


def kernels(event):
    info = event.get("kernel_info") or {}
    for key, label in (("compute_kernels", "Compute"), ("datamovement_kernels", "Data movement")):
        for item in info.get(key, []):
            yield label, item
