import pytest

from profiler.config import resolve
from profiler.cli import parser
from profiler.optimizations import compiler_options


def test_backend_defaults(tmp_path):
    cpu = resolve(tmp_path, {})
    assert (cpu.experiment, cpu.size, cpu.precision) == ("tiny_cnn", 8, "float32")
    tt = resolve(tmp_path, {"experiment": "resnet18", "backend": "ttsim"})
    assert (tt.size, tt.backward, tt.precision, tt.tt_mode) == (32, "none", "bfloat16", "metadata")
    with pytest.raises(ValueError, match="TT-specific"):
        resolve(tmp_path, {"tt_mode": "metadata"})


def test_compiler_routing(tmp_path):
    args = parser().parse_args(
        "run --backend ttsim --optimization-level 0 --no-fx-fusion --math-fidelity hifi3 --no-fp32-acc".split()
    )
    fx, pjrt = compiler_options(resolve(tmp_path, vars(args)).optimizations)
    assert fx == {"tt_enable_torch_fx_fusion_pass": False}
    assert pjrt == {
        "optimization_level": "0",
        "math_fidelity": "hifi3",
        "fp32_dest_acc_en": "false",
    }
    assert compiler_options({}) == ({}, {})
    with pytest.raises(ValueError, match="TT-specific"):
        resolve(tmp_path, {"optimization_level": 0})
    with pytest.raises(ValueError, match="constant evaluation"):
        resolve(tmp_path, {"backend": "ttsim", "const_eval": False, "const_eval_cpu": True})
