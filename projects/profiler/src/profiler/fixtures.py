"""Generate and check immutable tensors in a separate host process."""

import fcntl
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from tt_experiments import MODELS, make_model
from tt_trace.artifacts import OUTPUT, load, save
from tt_trace.ranking import fingerprint as identity

from .activity import peak_rss, record_peak
from .config import load_reference
from .probes import eager_probes
from .provenance import digest
from .tensors import fingerprint, read_tensors

FIXTURES = OUTPUT / "cache/fixtures"


def reference_tensors(reference, experiment, backward):
    meta = load_reference(reference, experiment, backward)
    fixture = read_tensors(reference / "inputs/fixture.pt")
    if fingerprint(fixture) != meta["fixture_sha256"]:
        raise ValueError("Reference inputs have changed since capture")
    return fixture


def fixture_and_reference(
    experiment,
    seed,
    size,
    reference=None,
    *,
    backward,
    precision="float32",
    probe_relu=None,
    probe_batchnorm=None,
):
    training = backward != "none"
    torch.manual_seed(seed)
    model = make_model(experiment, size).train(training)
    if reference:
        fixture = reference_tensors(reference, experiment, backward)
        model.load_state_dict({k: fixture[k] for k in model.state_dict()})
    else:
        if experiment == "batchnorm_check":
            inputs = model.fixture()
        else:
            inputs = {"x": torch.randn(*MODELS[experiment].input_shape(size, training))}
        # Preserve the original BatchNorm buffers across eager reference execution.
        fixture = {**model.state_dict(), **inputs}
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
        probes = (
            eager_probes(model, probe_relu, probe_batchnorm)
            if probe_relu or probe_batchnorm
            else {}
        )
        y = model(x)
        stats = {}
        if experiment == "batchnorm_check":
            y, observations = y
            stats = model.statistics(observations)
        if probe_relu and not any(k.startswith("probe:") for k in probes):
            raise ValueError(f"No ReLU modules matched {probe_relu!r}")
        if probe_batchnorm and not any(k.startswith("batchnorm:") for k in probes):
            raise ValueError(f"No BatchNorm modules matched {probe_batchnorm!r}")
        if not reference and "dy" not in fixture:
            # Sampling directly in BF16 would change the seeded gradient.
            fixture["dy"] = torch.randn_like(y, dtype=torch.float32)
        y.backward(fixture["dy"].to(dtype))
    finally:
        torch.set_num_threads(threads)
    expected = {"y": y.detach(), "x.grad": x.grad}
    expected.update(stats)
    expected.update({f"{k}.grad": v.grad for k, v in model.named_parameters()})
    expected.update(probes)
    return fixture, expected


def recipe(cfg, reference):
    model = MODELS[cfg["experiment"]]
    source = model.source
    inputs = None
    if reference:
        # Always check explicitly supplied weights, inputs and dy, including on hits.
        inputs = fingerprint(reference_tensors(reference, cfg["experiment"], cfg["backward"]))
    return {
        "model": cfg["experiment"],
        "model_sha256": digest(source),
        "catalogue": digest(source.with_name("__init__.py")),
        "generator": digest(Path(__file__)),
        **(
            {
                "probe_relu": cfg.get("probe_relu"),
                "probe_batchnorm": cfg.get("probe_batchnorm"),
                "probes": digest(Path(__file__).with_name("probes.py")),
            }
            if cfg.get("probe_relu") or cfg.get("probe_batchnorm")
            else {}
        ),
        "tensors": digest(Path(__file__).with_name("tensors.py")),
        "torch": torch.__version__,
        "torch_build": torch.__config__.show(),
        "cpu": torch.backends.cpu.get_cpu_capability(),
        "seed": cfg["seed"],
        "size": cfg["size"],
        "shape": list(model.input_shape(cfg["size"], cfg["backward"] != "none")),
        "precision": cfg["precision"],
        "backward": cfg["backward"],
        "supplied_fixture": inputs,
    }


def _reuse(folder, target, spec):
    try:
        meta = load(folder / "manifest.json")
        if meta["recipe"] != spec:
            return False
        for name in ("fixture", "eager"):
            path = target / f"{name}.pt"
            shutil.copyfile(folder / path.name, path)
            if digest(path) != meta["files"][name]:
                return False
            if fingerprint(read_tensors(path)) != meta[f"{name}_sha256"]:
                return False
        return True
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, EOFError):
        return False


def _generate(folder, target, spec, cfg, reference):
    fixture, expected = fixture_and_reference(
        cfg["experiment"],
        cfg["seed"],
        cfg["size"],
        reference,
        backward=cfg["backward"],
        precision=cfg["precision"],
        probe_relu=cfg.get("probe_relu"),
        probe_batchnorm=cfg.get("probe_batchnorm"),
    )
    meta = {"recipe": spec, "files": {}}
    with TemporaryDirectory(dir=folder) as tmp:
        for name, tensors in (("fixture", fixture), ("eager", expected)):
            path = Path(tmp) / f"{name}.pt"
            torch.save(tensors, path)
            meta["files"][name] = digest(path)
            meta[f"{name}_sha256"] = fingerprint(tensors)
            shutil.copyfile(path, target / path.name)
            path.replace(folder / path.name)
        # Publish last. A killed writer leaves either a valid pair or a miss.
        save(folder / "manifest.json", meta)


def prepare_inputs(run):
    cfg = load(run / "manifest.json")
    reference = Path(cfg["reference"]) if cfg.get("reference") else None
    spec = recipe(cfg, reference)
    folder = FIXTURES / identity(spec)
    folder.mkdir(parents=True, exist_ok=True)
    target = run / "inputs"
    refresh = cfg.get("refresh_fixture")
    with (folder / "lock").open("a") as lock:
        # Readers can copy independently. Recheck after upgrading a miss so that
        # only the first concurrent worker evaluates the eager model.
        fcntl.flock(lock, fcntl.LOCK_SH)
        status = "hit"
        if refresh or not _reuse(folder, target, spec):
            fcntl.flock(lock, fcntl.LOCK_EX)
            if refresh or not _reuse(folder, target, spec):
                status = "refresh" if refresh else "miss"
                _generate(folder, target, spec, cfg, reference)
        meta = load(folder / "manifest.json")
    cfg.setdefault("compilation", {}).update(fixture_cache=status, fixture_key=folder.name)
    cfg.update(
        input_shape=spec["shape"],
        batch_size=spec["shape"][0],
        fixture_sha256=meta["fixture_sha256"],
        eager_sha256=meta["eager_sha256"],
        reference_precision=cfg["precision"],
        reference_torch=torch.__version__,
    )
    record_peak(cfg, "fixtures", peak_rss())
    save(run / "manifest.json", cfg)


if __name__ == "__main__":
    import sys

    prepare_inputs(Path(sys.argv[1]))
