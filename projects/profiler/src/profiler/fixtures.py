"""Generate and check immutable tensors in a separate host process."""

from pathlib import Path

import torch

from tt_experiments import MODELS, make_model
from tt_trace.artifacts import load, save

from .tensors import fingerprint, read_tensors


def fixture_and_reference(experiment, seed, size, reference=None, *, forward_only=None):
    model_type = MODELS[experiment]
    if size not in model_type.sizes:
        raise ValueError(f"{experiment} supports --size {model_type.sizes}")
    meta = load(reference / "manifest.json") if reference else None
    if forward_only is None:
        forward_only = (meta.get("backward") if meta else model_type.backward_paths[0]) == "none"
    torch.manual_seed(seed)
    model = make_model(experiment, size).train(not forward_only)
    if reference:
        if meta["backend"] != "cpu" or meta["experiment"] != experiment:
            raise ValueError("Reference must be a CPU run of the selected experiment")
        if (meta.get("backward") == "none") != forward_only:
            raise ValueError("Reference and candidate must use the same training or inference mode")
        fixture = read_tensors(reference / "inputs/fixture.pt")
        if fingerprint(fixture) != meta["fixture_sha256"]:
            raise ValueError("Reference inputs have changed since capture")
        model.load_state_dict({k: fixture[k] for k in model.state_dict()})
    else:
        x = torch.randn(*model_type.input_shape(size, not forward_only))
        # Preserve the original BatchNorm buffers across eager reference execution.
        fixture = {**model.state_dict(), "x": x}
        if not forward_only:
            fixture.update({k: v.clone() for k, v in model.named_buffers()})
    if forward_only:
        with torch.no_grad():
            return fixture, {"y": model(fixture["x"])}
    # Match the isolated worker's reduction order. Small BatchNorm differences
    # at batch two can grow substantially through the residual blocks.
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        x = fixture["x"].clone().requires_grad_()
        y = model(x)
        if not reference:
            fixture["dy"] = torch.randn_like(y)
        y.backward(fixture["dy"])
    finally:
        torch.set_num_threads(threads)
    expected = {"y": y.detach(), "x.grad": x.grad}
    expected.update({f"{k}.grad": v.grad for k, v in model.named_parameters()})
    return fixture, expected


def prepare_inputs(run):
    cfg = load(run / "manifest.json")
    reference = Path(cfg["reference"]) if cfg.get("reference") else None
    fixture, expected = fixture_and_reference(
        cfg["experiment"],
        cfg["seed"],
        cfg["size"],
        reference,
        forward_only=cfg["backward"] == "none",
    )
    torch.save(fixture, run / "inputs/fixture.pt")
    torch.save(expected, run / "inputs/eager.pt")
    cfg.update(
        input_shape=list(fixture["x"].shape),
        batch_size=fixture["x"].shape[0],
        fixture_sha256=fingerprint(fixture),
        reference_torch=torch.__version__,
    )
    save(run / "manifest.json", cfg)


if __name__ == "__main__":
    import sys

    prepare_inputs(Path(sys.argv[1]))
