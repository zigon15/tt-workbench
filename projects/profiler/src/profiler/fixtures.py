"""Generate and check immutable tensors in a separate host process."""

from pathlib import Path

import torch

from tt_experiments import MODELS, make_model
from tt_trace.artifacts import load, save

from .activity import peak_rss, record_peak
from .config import load_reference
from .tensors import fingerprint, read_tensors


def fixture_and_reference(experiment, seed, size, reference=None, *, backward, precision="float32"):
    training = backward != "none"
    torch.manual_seed(seed)
    model = make_model(experiment, size).train(training)
    if reference:
        meta = load_reference(reference, experiment, backward)
        fixture = read_tensors(reference / "inputs/fixture.pt")
        if fingerprint(fixture) != meta["fixture_sha256"]:
            raise ValueError("Reference inputs have changed since capture")
        model.load_state_dict({k: fixture[k] for k in model.state_dict()})
    else:
        x = torch.randn(*MODELS[experiment].input_shape(size, training))
        # Preserve the original BatchNorm buffers across eager reference execution.
        fixture = {**model.state_dict(), "x": x}
        if training:
            fixture.update({k: v.clone() for k, v in model.named_buffers()})
    # Keep the fixture in its original precision. Cast only the operands used
    # for computation, just as the worker does when loading this fixture.
    dtype = getattr(torch, precision)
    model.to(dtype=dtype)
    x = fixture["x"].to(dtype, copy=True).requires_grad_(training)
    # Match the isolated worker's reduction order. Small BatchNorm differences
    # at batch two can grow substantially through the residual blocks.
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        if not training:
            with torch.no_grad():
                return fixture, {"y": model(x)}
        y = model(x)
        if not reference:
            # Sampling directly in BF16 would change the seeded gradient.
            fixture["dy"] = torch.randn_like(y, dtype=torch.float32)
        y.backward(fixture["dy"].to(dtype))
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
        backward=cfg["backward"],
        precision=cfg["precision"],
    )
    torch.save(fixture, run / "inputs/fixture.pt")
    torch.save(expected, run / "inputs/eager.pt")
    cfg.update(
        input_shape=list(fixture["x"].shape),
        batch_size=fixture["x"].shape[0],
        fixture_sha256=fingerprint(fixture),
        reference_precision=cfg["precision"],
        reference_torch=torch.__version__,
    )
    record_peak(cfg, "fixtures", peak_rss())
    save(run / "manifest.json", cfg)


if __name__ == "__main__":
    import sys

    prepare_inputs(Path(sys.argv[1]))
