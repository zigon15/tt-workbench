from concurrent.futures import ThreadPoolExecutor
from unittest.mock import Mock

import pytest
import torch

from profiler import fixtures
from tt_trace.artifacts import load, save


@pytest.fixture
def prepare(tmp_path, monkeypatch):
    monkeypatch.setattr(fixtures, "FIXTURES", tmp_path / "cache")

    def capture(label, **options):
        path = tmp_path / label
        (path / "inputs").mkdir(parents=True)
        cfg = {
            "experiment": "tiny_mlp",
            "backend": "cpu",
            "size": 32,
            "seed": 7,
            "precision": "float32",
            "backward": "none",
            "status": "completed",
        }
        save(path / "manifest.json", {**cfg, **options})
        fixtures.prepare_inputs(path)
        return load(path / "manifest.json")

    return capture


def test_one_reference_per_recipe(prepare, tmp_path, monkeypatch):
    generate = Mock(wraps=fixtures.fixture_and_reference)
    monkeypatch.setattr(fixtures, "fixture_and_reference", generate)
    with ThreadPoolExecutor(6) as pool:
        results = list(pool.map(prepare, map(str, range(6))))
    assert generate.call_count == 1
    assert sum(m["compilation"]["fixture_cache"] == "hit" for m in results) == 5
    assert len({(m["fixture_sha256"], m["eager_sha256"]) for m in results}) == 1
    (tmp_path / "0/inputs/fixture.pt").unlink()
    other = prepare("other", backend="ttsim", optimizations={"optimization_level": 1})
    assert other["compilation"]["fixture_cache"] == "hit"
    assert other["fixture_sha256"] == results[0]["fixture_sha256"]
    assert prepare("refresh", refresh_fixture=True)["compilation"]["fixture_cache"] == "refresh"
    assert generate.call_count == 2
    for name, value in (
        ("seed", 9),
        ("size", 64),
        ("precision", "bfloat16"),
        ("backward", "native"),
    ):
        meta = prepare(name, **{name: value})
        assert meta["compilation"]["fixture_cache"] == "miss"
    train = prepare("again", backward="native")
    assert train["compilation"]["fixture_cache"] == "hit"
    assert "dy" in fixtures.read_tensors(tmp_path / "again/inputs/fixture.pt")
    assert "x.grad" in fixtures.read_tensors(tmp_path / "again/inputs/eager.pt")


def test_corruption_and_explicit_reference(prepare, tmp_path):
    first = prepare("base")
    folder = fixtures.FIXTURES / first["compilation"]["fixture_key"]
    for name in ("fixture.pt", "eager.pt", "manifest.json"):
        (folder / name).write_bytes(b"damaged")
        rebuilt = prepare(name)
        assert rebuilt["compilation"]["fixture_cache"] == "miss"
        assert rebuilt["eager_sha256"] == first["eager_sha256"]
    reference = str(tmp_path / "base")
    prepare("supplied", reference=reference)
    assert prepare("repeat", reference=reference)["compilation"]["fixture_cache"] == "hit"
    torch.save({"x": torch.zeros(1)}, tmp_path / "base/inputs/fixture.pt")
    with pytest.raises(ValueError, match="changed"):
        prepare("altered", reference=reference)
