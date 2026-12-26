import pytest

from profiler.config import resolve


def test_backend_defaults(tmp_path):
    cpu = resolve(tmp_path, {})
    assert (cpu.experiment, cpu.size, cpu.precision) == ("tiny_cnn", 8, "float32")
    tt = resolve(tmp_path, {"experiment": "resnet18", "backend": "ttsim"})
    assert (tt.size, tt.backward, tt.precision, tt.tt_mode) == (32, "none", "bfloat16", "metadata")
    with pytest.raises(ValueError, match="TT-specific"):
        resolve(tmp_path, {"tt_mode": "metadata"})
