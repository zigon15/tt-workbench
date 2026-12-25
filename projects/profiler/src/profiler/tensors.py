"""PyTorch-specific capture and comparison helpers."""

import hashlib

import torch


def fingerprint(tensors):
    digest = hashlib.sha256()
    for name, tensor in sorted(tensors.items()):
        digest.update(f"{name}:{tensor.dtype}:{list(tensor.shape)}:".encode())
        # BatchNorm's num_batches_tracked is a scalar; byte views require a dimension.
        digest.update(tensor.detach().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def read_tensors(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def tensor_specs(value):
    if isinstance(value, torch.Tensor):
        return {"shape": list(value.shape), "dtype": str(value.dtype)}
    if isinstance(value, (list, tuple)):
        return [tensor_specs(item) for item in value]
    return None
