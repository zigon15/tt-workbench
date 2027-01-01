"""Desktop capture and CLI parity, with no device required."""

import json

import pytest
from PySide6.QtCore import QEvent, QEventLoop, Qt, QTimer
from PySide6.QtGui import QHelpEvent
from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox, QToolButton, QToolTip

from profiler.api import Progress, resolve_job
from profiler.cli import parser, request_from_args
from profiler.config import catalog, resolve
from tt_explorer.profiling.dialog import ProfileDialog
from tt_explorer.profiling.progress import failure_detail
from tt_explorer.ui.controls import select
from tt_explorer.ui.style import AMBER, ERROR, TEAL
from tt_explorer.views.compare_dialog import CompareDialog
from tt_explorer.window import Viewer
from tt_trace.artifacts import WORKSPACE, load, saved_profile
from tt_trace.patches import ALIGNED_PROMOTED


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication(["test", "-platform", "offscreen"])


def test_aligned_dialog_and_suite_round_trip(tmp_path, app):
    dialog = ProfileDialog(None, catalog(), tmp_path)
    fields = dialog.fields
    assert "stack" not in fields
    assert ALIGNED_PROMOTED.isdisjoint(dialog.patches.available)
    groups = catalog()["fix_sets"]
    listing = dialog.patches.standard_list
    assert listing.isHidden()
    dialog.patches.standard.click()
    assert not listing.isHidden()
    assert [listing.item(i).text() for i in range(listing.count())] == list(groups["xla"])
    standard = catalog()["standard_fixes"]
    assert "tt-metal/06-matmul-tiles.patch" in standard
    for repo, number, name in (
        ("tt-mlir", "07", "sharded-readback"),
        ("tt-metal", "07", "reduction-shards"),
        ("tt-mlir", "09", "conv-padding-order"),
        ("tt-mlir", "10", "conv-halo-capacity"),
        ("tt-metal", "08", "conv-sliced-weight-packing"),
    ):
        assert f"{repo}/{number}-{name}.patch" in standard
        assert name not in dialog.patches.available
    for multi in (True, False):
        dialog.multi.setChecked(multi)
        data = dialog.validated()
        assert data, dialog.message.text()
        assert all(p.stack == "aligned" for p in resolve_job(data).profiles)
        dialog.populate(data)
        fixes = catalog()["standard_fixes"]
        shown = {
            listing.item(i).text(): listing.item(i).toolTip().splitlines()
            for i in range(listing.count())
        }
        assert shown == groups["xla"]
        assert shown["conv-transpose-shard-consistency"] == [
            "tt-metal/01-use-original-matmul-eligibility.patch",
            "tt-mlir/01-query-transpose-slice.patch",
            "tt-metal/02-test-dram-config.patch",
        ]
        assert "tt-mlir/04-save-population-variance.patch" in fixes
        assert "tt-metal/04-pool-ties.patch" in fixes
        assert "tt-mlir/04-sdpa-config.patch" in fixes
        assert "tt-xla/02-tracy-env-init.patch" not in fixes
        assert "tt-mlir/09-conv-padding-order.patch" in fixes
        assert "tt-metal/07-reduction-shards.patch" in fixes
        assert "tt-metal/06-matmul-tiles.patch" in fixes
        assert "tt-mlir/07-sharded-readback.patch" in fixes
        assert "tt-mlir/10-conv-halo-capacity.patch" in fixes
        assert "tt-metal/08-conv-sliced-weight-packing.patch" in fixes
    select(fields["frontend"], "crank")
    assert dialog.patches.standard.toolTip() == dialog.warning.toolTip()
    assert {listing.item(i).text() for i in range(listing.count())} == set(groups["crank"])
    assert "conv-transpose-shard-consistency · tt-metal, tt-mlir" in dialog.warning.toolTip()
    assert "batch-norm-running-var" not in dialog.warning.toolTip()
    assert "31 shared backend fixes" in dialog.warning.text()
    assert groups["crank"]["crank-scatter-row"] == ["tt-metal/01-scatter-row.patch"]
    assert groups["crank"]["crank-mock-mesh"] == ["tt-mlir/01-mock-mesh.patch"]
    assert groups["crank"]["crank-transpose-compute"] == ["tt-mlir/01-transpose-compute.patch"]
    assert groups["crank"]["crank-spatial-index"] == ["tt-mlir/01-index.patch"]
    assert groups["crank"]["bf16-roundtrip"] == ["tt-mlir/06-bf16-roundtrip.patch"]
    assert groups["crank"]["crank-batch-norm"] == ["tt-mlir/01-training.patch"]
    assert not fields["probe_relu"].isEnabled()
    assert not fields["probe_batchnorm"].isEnabled()
    select(fields["execution"], "compiled")
    assert fields["probe_batchnorm"].isEnabled() and fields["probe_relu"].isEnabled()
    fields["probe_batchnorm"].setText("layer4.*")
    fields["probe_relu"].setText("*")
    data = dialog.validated()
    assert data, dialog.message.text()
    dialog.populate(data)
    assert fields["probe_batchnorm"].text() == "layer4.*"
    assert fields["probe_relu"].text() == "*"
    select(fields["backend"], "cpu")
    assert not dialog.warning.toolTip()
    assert "stack" not in dialog.configuration()
    dialog.close()


def test_quick_cnn_preset(tmp_path, app):
    from tt_trace.artifacts import WORKSPACE, load

    data = load(WORKSPACE / "benchmarks/presets/cnn-quick.json")
    dialog = ProfileDialog(None, catalog(), tmp_path, data)
    assert resolve_job(dialog.validated()).profiles == resolve_job(data).profiles
    dialog.populate({"version": 1, "experiment": "resnet18_projection"})
    assert "resnet18_block" not in dialog.picker.rows
    assert dialog.value("experiment") == "resnet18_projection"
    assert dialog.value("size") == 2
    for name in (
        "resnet18_batchnorm",
        "resnet18_final_batchnorm",
        "resnet18_maxpool",
        "decoder_upsample",
    ):
        dialog.populate({"version": 1, "experiment": name})
        assert name not in dialog.picker.rows
        assert dialog.value("experiment") == name
        box = dialog.fields["experiment"]
        assert not box.view().isRowHidden(box.findData(name))
        assert resolve_job(dialog.validated()).profiles[0].backward == "native"
    dialog.close()


def test_batchnorm_isolated_preset(tmp_path, app):
    from tt_trace.artifacts import WORKSPACE, load

    data = load(WORKSPACE / "benchmarks/presets/alignment-batchnorm.json")
    dialog = ProfileDialog(None, catalog(), tmp_path, data)
    assert resolve_job(dialog.validated()).profiles == resolve_job(data).profiles
    dialog.populate({"version": 1, "experiment": "tiny_mlp"})
    assert "batchnorm_check" not in dialog.picker.rows
    dialog.close()


def test_rounding_diagnostic_uses_standard_build(tmp_path, app):
    data = {
        "version": 1,
        "profiles": [
            {"version": 1, "experiment": "bf16_roundtrip", "backend": "ttsim", "steps": 1}
        ],
    }
    dialog = ProfileDialog(None, catalog(), tmp_path, data)
    assert resolve_job(dialog.validated()).profiles == resolve_job(data).profiles
    assert not dialog.validated().get("performance_patches")
    assert "bf16-roundtrip" not in dialog.patches.available
    dialog.close()


def test_xla_mode_guidance_and_saved_profiles(tmp_path, app):
    dialog = ProfileDialog(None, catalog(), tmp_path)
    dialog.multi.setChecked(False)
    field = dialog.fields["tt_mode"]
    assert dialog.labels["tt_mode"].text() == "TT-XLA execution mode"
    assert field.currentText() == "Diagnostics (metadata)"
    assert "repeat backward" in dialog.xla_hint.text()
    assert "Performance" in field.toolTip()
    select(field, "default")
    assert field.currentText() == "Performance (default)"
    assert "source links" in dialog.xla_hint.text()
    assert not dialog.fields["probe_relu"].isEnabled()
    saved = dialog.validated()
    assert saved["tt_mode"] == "default"
    dialog.populate(saved)
    assert dialog.value("tt_mode") == "default"
    dialog.populate({"version": 1, "experiment": "tiny_mlp", "backend": "ttsim"})
    assert dialog.value("tt_mode") == "metadata"
    assert dialog.fields["probe_relu"].isEnabled()
    select(dialog.fields["frontend"], "crank")
    assert dialog.xla_hint.isHidden()
    dialog.close()


def test_crank_dialog_and_suite_round_trip(tmp_path, app):
    dialog = ProfileDialog(None, catalog(), tmp_path)
    dialog.multi.setChecked(False)
    fields = dialog.fields
    select(fields["experiment"], "tiny_mlp")
    select(fields["frontend"], "crank")
    assert dialog.value("execution") == "eager"
    assert not fields["tt_mode"].isEnabled()
    assert not fields["optimization_level"].isEnabled()
    select(fields["noc"], True)
    assert resolve_job(dialog.validated()).profiles[0].noc
    select(fields["execution"], "regional")
    assert fields["optimization_level"].isEnabled()
    assert not fields["math_fidelity"].isEnabled()
    select(fields["optimization_level"], 2)
    for multi in (False, True):
        dialog.multi.setChecked(multi)
        data = dialog.validated()
        assert data, dialog.message.text()
        for p in resolve_job(data).profiles:
            assert (p.frontend, p.execution, p.tt_mode) == ("crank", "regional", None)
            assert p.optimizations == {"optimization_level": 2}
        dialog.populate(data)
        assert resolve_job(dialog.configuration()).profiles == resolve_job(data).profiles
    select(fields["frontend"], "xla")
    assert dialog.value("optimization_level") is None
    assert fields["tt_mode"].isEnabled()
    assert all(p.frontend == "xla" for p in resolve_job(dialog.configuration()).profiles)
    dialog.close()


def test_crank_mixed_levels(tmp_path, app):
    data = load(WORKSPACE / "benchmarks/presets/crank-levels.json")
    assert [p["optimization_level"] for p in data["profiles"]] == [0, 1, 2]
    dialog = ProfileDialog(None, catalog(), tmp_path, data)
    assert resolve_job(dialog.configuration()).profiles == resolve_job(data).profiles
    select(dialog.fields["execution"], "eager")
    assert not dialog.fields["optimization_level"].isEnabled()
    assert all(not p.optimizations for p in resolve_job(dialog.configuration()).profiles)
    dialog.close()


def test_shared_patch_survives_frontend_switch(tmp_path, app):
    dialog = ProfileDialog(None, catalog(), tmp_path)
    dialog.multi.setChecked(True)
    rows = dialog.patches.sets
    name = "crank-native-scatter"
    item = next(rows.item(i) for i in range(rows.count()) if name in rows.item(i).text())
    assert not item.isHidden()
    item.setCheckState(Qt.CheckState.Checked)
    for frontend in ("xla", "crank", "xla"):
        select(dialog.fields["frontend"], frontend)
        assert not item.isHidden()
        assert dialog.validated()["performance_patches"] == [name]
    dialog.close()


def test_crank_candidate_picker(tmp_path, app, monkeypatch):
    from profiler import patches

    monkeypatch.setattr(patches, "PATCHES", tmp_path / "patches/performance")
    path = tmp_path / "sample.patch"
    path.write_text("--- a/tt-crank/example\n+++ b/tt-crank/example\n@@ -1 +1 @@\n-old\n+new\n")
    patches.import_patch("crank-example", "tt-mlir", path, kind="candidate")
    patches.import_patch("xla-example", "tt-xla", path, kind="candidate")
    dialog = ProfileDialog(None, catalog(), tmp_path)
    dialog.multi.setChecked(True)
    select(dialog.fields["frontend"], "crank")
    assert dialog.tabs.isTabVisible(dialog.patch_tab)
    rows = dialog.patches.sets
    visible = [rows.item(i) for i in range(rows.count()) if not rows.item(i).isHidden()]
    assert len(visible) == 1 and "crank-example" in visible[0].text()
    visible[0].setCheckState(Qt.CheckState.Checked)
    data = dialog.validated()
    assert data, dialog.message.text()
    assert data["performance_patches"] == ["crank-example"]
    dialog.populate(data)
    assert dialog.configuration()["performance_patches"] == ["crank-example"]
    select(dialog.fields["frontend"], "xla")
    assert not dialog.validated()
    assert "frontend crank" in dialog.message.text()
    dialog.close()


def test_history_category_selection(tmp_path, app):
    dialog = ProfileDialog(None, catalog(), tmp_path)
    dialog.multi.setChecked(False)
    assert dialog.purpose.currentText() == "Performance"
    select(dialog.fields["noc"], False)
    assert dialog.purpose.currentText() == "Verification"
    dialog.fields["probe_relu"].setText("*")
    assert dialog.purpose.currentText() == "Diagnostics"
    dialog.fields["probe_relu"].clear()
    dialog.experimental.setChecked(True)
    assert dialog.purpose.currentText() == "Experiments"
    dialog.experimental.setChecked(False)
    select(dialog.fields["noc"], True)
    select(dialog.purpose, "verification")
    assert dialog.selection["purpose"] == "verification"
    select(dialog.purpose, "candidate")
    assert dialog.selection["experimental"]
    select(dialog.purpose, "benchmark")
    select(dialog.fields["noc"], False)
    assert dialog.validated() is None
    assert "timed TT-Sim" in dialog.message.text()
    select(dialog.fields["noc"], True)
    assert dialog.validated() and dialog.selection["purpose"] == "benchmark"
    select(dialog.fields["backend"], "cpu")
    assert dialog.purpose.currentText() == "Performance"
    dialog.reset_purpose.click()
    assert dialog.purpose.currentText() == "Diagnostics"
    assert dialog.selection["purpose"] == "diagnostic"
    dialog.close()


def test_retry_shows_original_category(tmp_path, app):
    from tt_trace.artifacts import save

    original = tmp_path / "suites/original"
    original.mkdir(parents=True)
    save(original / "suite.json", {"provenance": {"purpose": "verification"}})
    request = {
        "version": 1,
        "retry_of": "original",
        "profiles": [{"version": 1, "experiment": "tiny_mlp", "backend": "cpu"}],
    }
    dialog = ProfileDialog(None, catalog(), tmp_path, request)
    assert dialog.purpose.currentText() == "Verification"
    assert not dialog.purpose.isEnabled()
    assert dialog.selection["purpose"] == "verification"
    dialog.close()


def test_relu_probe_settings(tmp_path, app):
    dialog = ProfileDialog(None, catalog(), tmp_path)
    dialog.multi.setChecked(False)
    select(dialog.fields["experiment"], "resnet18")
    dialog.fields["probe_relu"].setText("layer4.*")
    settings = dialog.validated()
    assert settings["probe_relu"] == "layer4.*"
    dialog.populate(settings)
    assert dialog.fields["probe_relu"].text() == "layer4.*"
    dialog.fields["probe_relu"].clear()
    assert "probe_relu" not in dialog.validated()
    dialog.close()


def test_dialog_cli_parity(tmp_path, app, monkeypatch):
    schema = catalog()
    dialog = ProfileDialog(None, schema, tmp_path)
    dialog.multi.setChecked(False)
    fields = dialog.fields
    initial = dialog.configuration()
    assert initial["backend"] == "ttsim" and initial["noc"] is True
    assert initial["precision"] == "bfloat16"
    select(fields["backend"], "cpu")
    assert not fields["fx_fusion"].isEnabled()
    assert dialog.value("noc") is False and "noc" not in dialog.configuration()
    assert resolve(tmp_path, dialog.configuration()) == resolve(tmp_path, {})
    select(fields["backend"], "ttsim")
    assert dialog.configuration() == initial
    assert not dialog.warning.isHidden()
    select(fields["experiment"], "single_conv")
    select(fields["backward"], "none")
    select(fields["noc"], True)
    assert dialog.warning.isHidden()
    assert "noc_firmware" in failure_detail("noc_at_len_be=0", dialog.configuration())
    select(fields["experiment"], "resnet18")
    assert dialog.value("size") == 64
    assert dialog.value("backward") == "native"
    select(fields["backward"], "none")
    assert dialog.warning.isHidden()
    assert fields["backward"].isEnabled()
    select(fields["optimization_level"], 0)
    select(fields["const_eval"], False)
    assert not fields["const_eval_cpu"].isEnabled()
    select(fields["noc"], True)
    fields["name"].setText("Level 0 'baseline'")
    profile = dialog.configuration()
    assert profile["backward"] == "none" and profile["precision"] == "bfloat16"
    assert profile["const_eval"] is False and profile["optimization_level"] == 0
    path = tmp_path / "profile.json"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *_: (str(path), ""))
    dialog.write()
    args = parser().parse_args(["run", "--config", str(path)])
    expected = resolve_job(request_from_args(args), tmp_path)
    assert expected == resolve_job(profile, tmp_path)
    dialog.populate(expected.profiles[0].preset())
    assert resolve_job(dialog.configuration(), tmp_path) == expected
    fields["steps"].setText("0")
    assert dialog.validated() is None
    dialog.close()


def test_benchmark_mode_and_clearing_saved_limit(tmp_path, app):
    profile = {"version": 1, "backend": "ttsim", "backward": "none", "noc": True, "timeout": 900}
    suite = {
        "version": 1,
        "profiles": [{**profile, "experiment": k} for k in ("tiny_mlp", "resnet18")],
    }
    dialog = ProfileDialog(None, catalog(), tmp_path, suite)
    select(dialog.fields["noc"], "benchmark")
    dialog.fields["timeout"].clear()
    config = dialog.validated()
    assert config["workers"] == 6
    assert all(
        p.device_timing and not p.noc and p.timeout is None for p in resolve_job(config).profiles
    )
    dialog.populate(config)
    assert dialog.configuration() == config
    select(dialog.fields["noc"], True)
    assert all(p.device_timing and p.noc for p in resolve_job(dialog.configuration()).profiles)
    dialog.close()


def test_presets_keep_backend_and_noc_choices(tmp_path, app):
    dialog = ProfileDialog(None, catalog(), tmp_path)
    dialog.populate({"version": 1})
    assert resolve(tmp_path, dialog.configuration()) == resolve(tmp_path, {})
    dialog.populate({"version": 1, "backend": "ttsim"})
    assert dialog.value("noc") is False
    select(dialog.fields["noc"], True)
    select(dialog.fields["noc"], False)
    select(dialog.fields["backend"], "cpu")
    select(dialog.fields["backend"], "ttsim")
    assert dialog.configuration()["noc"] is False
    dialog.close()


def test_suite_preserves_overrides_and_rejects_invalid_load(tmp_path, app, monkeypatch):
    common = {"version": 1, "backend": "ttsim", "timeout": 900}
    suite = {
        "version": 1,
        "profiles": [
            {**common, "experiment": "tiny_cnn"},
            {**common, "experiment": "tiny_mlp", "const_eval_cpu": True},
        ],
    }
    dialog = ProfileDialog(None, catalog(), tmp_path, suite)
    assert dialog.fields["timeout"].text() == "900"
    assert resolve_job(dialog.configuration()).profiles == resolve_job(suite).profiles
    select(dialog.fields["const_eval"], False)
    edited = dialog.validated()
    assert all("const_eval_cpu" not in p and p["timeout"] == 900 for p in edited["profiles"])

    path = tmp_path / "bad.json"
    suite["profiles"][1]["steps"] = 100001
    path.write_text(json.dumps(suite))
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *_: (str(path), ""))
    dialog.read()
    assert "Invalid step count" in dialog.message.text()
    assert dialog.configuration() == edited
    dialog.close()


@pytest.mark.parametrize("duplicate", [False, True])
def test_profile_guidance_on_fields_and_labels(tmp_path, app, duplicate):
    schema = catalog()
    profile = {"version": 1, "backend": "ttsim", "noc": False, "dram_saving": True}
    dialog = ProfileDialog(None, schema, tmp_path, profile if duplicate else None)
    assert dialog.value("noc") == (not duplicate)
    assert not dialog.findChildren(QToolButton, "help")
    assert "output" not in dialog.configuration()
    for key, field in {**dialog.fields, "output": dialog.directory}.items():
        assert dialog.labels[key].toolTip() == field.toolTip()
        if key in ("name", "experiment", "seed", "size"):
            assert not field.toolTip() and not field.whatsThis()
        else:
            assert field.accessibleDescription()
            assert field.whatsThis() == field.toolTip()
            for phrase in ("across runs", "Recommended:", "What to measure:", "Start with"):
                assert phrase not in field.toolTip()
    dialog.close()


def test_backward_help_distinguishes_gradient_paths(tmp_path, app):
    dialog = ProfileDialog(None, catalog(), tmp_path)
    dialog.multi.setChecked(False)
    fields = dialog.fields
    paths = fields["backward"].accessibleDescription()
    assert "Native:" in paths and "circular buffer" in paths
    assert "Matmul:" in paths and "two matrix multiplications" in paths
    assert "1×1" in paths and "forward pass stays unchanged" in paths
    assert "BF16" in paths and "Inference only:" in paths
    assert "clears gradients" in fields["steps"].toolTip()
    select(fields["backend"], "cpu")
    assert "circular buffer" not in fields["backward"].toolTip()
    select(fields["backward"], "none")
    assert "clears gradients" not in fields["steps"].toolTip()
    select(fields["experiment"], "resnet18")
    assert "Matmul" not in fields["backward"].toolTip()
    dialog.close()


def test_profile_help_follows_workload_and_runtime(tmp_path, app):
    schema = json.loads(json.dumps(catalog()))
    schema["tolerances"]["bfloat16"] = {"atol": 0.2, "rtol": 0.06, "relative_l2": 0.03}
    dialog = ProfileDialog(None, schema, tmp_path)
    dialog.multi.setChecked(False)
    fields = dialog.fields
    select(fields["backend"], "cpu")
    assert "FP32" in fields["atol"].toolTip()
    for key in ("noc", "profiler_program_support_count"):
        assert not fields[key].isEnabled() and dialog.labels[key].isEnabled()
        assert "Select TT-Sim" in fields[key].toolTip()
    select(fields["backend"], "ttsim")
    for key, limit in schema["tolerances"]["bfloat16"].items():
        assert f"BF16 default when blank: {limit}" in fields[key].accessibleDescription()
    assert "Unavailable" not in fields["noc"].toolTip()
    select(fields["noc"], False)
    buffer = fields["profiler_program_support_count"]
    assert "Benchmark or Full" in buffer.toolTip()
    select(fields["noc"], True)
    assert "Unavailable" not in buffer.toolTip()
    select(fields["experiment"], "resnet18")
    assert "8,000 programs" in buffer.toolTip()
    assert "drop NoC records" in buffer.toolTip()
    assert not fields["size"].toolTip()
    backward = fields["backward"]
    assert "BatchNorm" in backward.toolTip()
    assert not backward.model().item(backward.findData("matmul")).isEnabled()
    assert dialog.value("backward") == "native"
    assert "experimental" in dialog.warning.text()
    values = dialog.configuration()
    assert "timeout" not in values
    assert fields["timeout"].placeholderText() == "Unlimited"
    select(fields["backend"], "cpu")
    assert "timeout" not in dialog.configuration()
    select(fields["backend"], "ttsim")
    fields["timeout"].selectAll()
    fields["timeout"].insert("120")
    select(backward, "none")
    assert dialog.configuration()["timeout"] == 120
    assert resolve(tmp_path, values).backward == "native"
    dialog.populate({**values, "timeout": 900})
    assert dialog.configuration()["timeout"] == 900
    assert dialog.value("backward") == "native"
    with pytest.raises(ValueError, match="Unsupported backward"):
        dialog.populate({**values, "backward": "matmul"})
    select(fields["experiment"], "tiny_cnn")
    assert backward.model().item(backward.findData("matmul")).isEnabled()
    dialog.close()


def test_compiler_help(tmp_path, app):
    schema = json.loads(json.dumps(catalog()))
    dialog = ProfileDialog(None, schema, tmp_path)
    select(dialog.fields["backend"], "cpu")
    dialog.tabs.setCurrentIndex(1)
    dialog.show()
    app.processEvents()
    for key, option in schema["optimizations"].items():
        field = dialog.fields[key]
        assert field.isVisible() and not field.isEnabled()
        assert field.accessibleName() == option["label"]
        description = field.accessibleDescription()
        assert "Select TT-Sim" in description
        for line in option["help"].splitlines():
            assert line in description
        assert option["tradeoff"] in description and option["measure"] in description
        assert ("Experimental" in description) == option["experimental"]
    assert "0: baseline" in dialog.fields["optimization_level"].accessibleDescription()
    assert "Fewer output tiles" in dialog.fields["fp32_acc"].toolTip()
    assert "reduced precision" in dialog.fields["fp32_acc"].toolTip()
    dialog.close()


@pytest.mark.parametrize("tab,key", [(0, "steps"), (1, "optimization_level"), (2, "rtol")])
def test_profile_help_hover(tmp_path, app, tab, key):
    dialog = ProfileDialog(None, catalog(), tmp_path)
    dialog.multi.setChecked(False)
    select(dialog.fields["backend"], "ttsim")
    dialog.tabs.setCurrentIndex(tab)
    dialog.show()
    app.processEvents()
    initial = dialog.configuration()
    for widget in (dialog.fields[key], dialog.labels[key]):
        pos = widget.rect().center()
        app.sendEvent(widget, QHelpEvent(QEvent.Type.ToolTip, pos, widget.mapToGlobal(pos)))
        assert QToolTip.isVisible() and QToolTip.text() == widget.toolTip()
        assert QToolTip.text() == dialog.fields[key].toolTip()
        QToolTip.hideText()
    assert dialog.configuration() == initial
    dialog.close()


def test_compiler_guidance_and_resets_follow_workload(tmp_path, app):
    schema = catalog()
    dialog = ProfileDialog(None, schema, tmp_path)
    dialog.multi.setChecked(False)
    fields, compiler = dialog.fields, dialog.compiler
    select(fields["backend"], "ttsim")
    assert fields["dram_saving"].isEnabled()
    assert "tt_python" not in fields
    select(fields["experiment"], "resnet18")
    select(fields["backward"], "none")
    assert "fixed weights" in fields["const_eval"].toolTip()
    assert not dialog.reset_compiler.isEnabled()
    initial = dialog.configuration()
    select(fields["optimization_level"], 0)
    select(fields["tt_mode"], "default")
    select(fields["const_eval_cpu"], True)
    select(fields["const_eval"], False)
    assert "Constant evaluation is Off" in fields["const_eval_cpu"].toolTip()
    assert "const_eval_cpu" not in dialog.configuration()
    for key in ("optimization_level", "const_eval", "tt_mode"):
        assert "Modified" in fields[key].toolTip()
        assert not compiler[key].reset.isHidden()
    compiler["const_eval"].reset.click()
    assert "const_eval" not in dialog.configuration()
    assert dialog.configuration()["const_eval_cpu"] is True
    assert dialog.configuration()["optimization_level"] == 0
    dialog.reset_compiler.click()
    assert dialog.configuration() == initial
    assert not dialog.reset_compiler.isEnabled()
    assert all(field.reset.isHidden() for field in compiler.values())
    dialog.close()


def test_compiler_help_with_older_catalog(tmp_path, app):
    schema = catalog()
    option = schema["optimizations"]["const_eval"]
    for field in ("recommendation", "tradeoff", "measure", "experimental"):
        del option[field]
    del option["inference_recommendation"]
    option["help"] = "Fold <constants> & reuse."
    dialog = ProfileDialog(None, schema, tmp_path)
    select(dialog.fields["experiment"], "resnet18")
    field = dialog.fields["const_eval"]
    assert "&lt;constants&gt; &amp; reuse." in field.toolTip()
    assert option["help"] in field.accessibleDescription()
    dialog.close()


def test_resnet_training_reference(tmp_path, app):
    path = tmp_path / "resnet18/cpu"
    path.mkdir(parents=True)
    meta = {
        "format": 1,
        "backend": "cpu",
        "status": "completed",
        "experiment": "resnet18",
        "seed": 7,
        "size": 32,
        "steps": 1,
        "backward": "native",
    }
    (path / "manifest.json").write_text(json.dumps(meta))
    dialog = ProfileDialog(None, catalog(), tmp_path)
    dialog.populate({"version": 1, "backend": "ttsim", "reference": str(path)})
    backward = dialog.fields["backward"]
    assert dialog.value("size") == 32
    assert dialog.value("backward") == "native"
    assert resolve(tmp_path, dialog.configuration()).backward == "native"
    for choice in ("none", "matmul"):
        assert not backward.model().item(backward.findData(choice)).isEnabled()
    select(dialog.fields["reference"], None)
    assert dialog.value("backward") == "native"
    assert backward.model().item(backward.findData("none")).isEnabled()
    dialog.close()


def test_reference_fields(tmp_path, app):
    path = tmp_path / "tiny_cnn/cpu"
    path.mkdir(parents=True)
    meta = {
        "format": 1,
        "backend": "cpu",
        "status": "completed",
        "experiment": "tiny_cnn",
        "seed": 0,
        "size": 16,
        "steps": 3,
        "backward": "none",
    }
    (path / "manifest.json").write_text(json.dumps(meta))
    dialog = ProfileDialog(None, catalog(), tmp_path)
    dialog.multi.setChecked(False)
    select(dialog.fields["backend"], "cpu")
    select(dialog.fields["reference"], str(path))
    for key in ("seed", "size", "backward"):
        assert not dialog.fields[key].isEnabled()
    assert not dialog.fields["seed"].toolTip()
    for key in ("size", "backward"):
        assert "selected CPU reference" in dialog.fields[key].toolTip()
    values = dialog.configuration()
    assert "seed" not in values and "size" not in values
    assert values["steps"] == 3 and values["backward"] == "none"
    assert resolve(tmp_path, values).size == 16
    assert resolve(tmp_path, {"reference": str(path)}) == resolve(tmp_path, values)
    dialog.populate(values)
    assert values == dialog.configuration()
    select(dialog.fields["reference"], None)
    for key in ("seed", "size", "backward"):
        assert dialog.fields[key].isEnabled()
        assert "Unavailable" not in dialog.fields[key].toolTip()
    assert not dialog.fields["size"].toolTip()
    assert not dialog.labels["size"].whatsThis()
    assert not dialog.fields["size"].accessibleDescription()
    with pytest.raises(ValueError, match="training or inference"):
        dialog.populate({**values, "backward": "native"})
    dialog.close()


def run_job(button, launch):
    loop = QEventLoop()
    status = []
    timer = QTimer()
    timer.setSingleShot(True)
    timer.timeout.connect(loop.quit)
    timer.start(60000)

    def done(code):
        status.append(code)
        loop.quit()

    button.completed.connect(done)
    launch()
    loop.exec()
    button.completed.disconnect(done)
    assert status, "No profiler completion message"
    return status[0]


def test_desktop_capture_and_duplicate(tmp_path, app, monkeypatch):
    window = Viewer(tmp_path)
    window.show()
    button = window.profile
    assert window.run is None
    assert button.progress.isHidden()

    def choose_cpu(dialog):
        dialog.multi.setChecked(False)
        select(dialog.fields["backend"], "cpu")
        dialog.allow_dirty.setChecked(True)
        dialog.submit()
        return dialog.result()

    monkeypatch.setattr(ProfileDialog, "exec", choose_cpu)
    assert run_job(button, button.primary) == 0
    first = window.run
    assert first.meta["numeric_pass"] and first.events
    assert first.path == button.path
    assert button.progress.isHidden()
    assert TEAL in button.progress.bar.styleSheet()
    assert not button.progress.timer.isActive()
    assert button.progress.phase.text() == "Capture completed"
    assert "4 / 4 phases complete" in button.progress.summary.text()
    assert button.progress.logs.toPlainText().count("step=0 phase=forward") == 1
    monkeypatch.setattr(ProfileDialog, "exec", lambda _: 0)
    button.primary()
    assert window.run is first and button.progress.isHidden()

    def running():
        if button.action != "capture":
            return
        assert button.progress.isVisible() and window.vertical.isHidden()
        assert not window.runs_button.isEnabled()
        assert window.run is None and not window.indices
        assert all(not pane.rendered for pane in window.tabs.panes)
        assert window.history_panel.timeline.run is None
        assert first.path.is_dir()
        window.select_run(first.path)
        assert window.run is None

    button.started.connect(running)
    monkeypatch.setattr(ProfileDialog, "__init__", lambda *a: pytest.fail("rerun opened editor"))
    monkeypatch.setattr(QMessageBox, "question", lambda *a: QMessageBox.StandardButton.Yes)
    assert run_job(button, lambda: button.configure("again")) == 0
    button.started.disconnect(running)
    assert button.progress.isHidden() and window.vertical.isVisible()
    assert button.progress.logs.toPlainText().count("step=0 phase=forward") == 1
    assert first.path != window.run.path
    assert first.meta["fixture_sha256"] == window.run.meta["fixture_sha256"]
    assert saved_profile(first.meta) == saved_profile(window.run.meta)
    window.step.setCurrentIndex(1)
    comparison = CompareDialog(window)
    assert comparison.job.wait(10000)
    app.processEvents()
    assert comparison.report["filters"]["step"] == 0
    assert comparison.metrics.topLevelItemCount() == len(comparison.report["metrics"])
    assert comparison.groups.topLevelItemCount() > 0
    assert comparison.report["warnings"] == []
    comparison.close()
    window.close()


@pytest.mark.parametrize("accept", [False, True])
def test_dirty_consent_is_only_requested_at_submission(tmp_path, app, monkeypatch, accept):
    from profiler import api

    window = Viewer(tmp_path)
    calls = []

    def submit(request, *, allow_dirty, **kwargs):
        calls.append(allow_dirty)
        assert "allow_dirty" not in request
        if not allow_dirty:
            raise api.DirtySources("Local changes")
        return api.Result(tmp_path, 130)

    def choose_cpu(dialog):
        assert not calls
        select(dialog.fields["backend"], "cpu")
        dialog.submit()
        return dialog.result()

    answer = QMessageBox.StandardButton.Yes if accept else QMessageBox.StandardButton.No
    monkeypatch.setattr(api, "run_profile", submit)
    monkeypatch.setattr(ProfileDialog, "exec", choose_cpu)
    monkeypatch.setattr(QMessageBox, "question", lambda *a: answer)
    assert run_job(window.profile, window.profile.primary) == 130
    assert calls == ([False, True] if accept else [False])
    assert not window.profile.progress.timer.isActive()
    window.close()


def test_failed_capture_keeps_logs_and_partial_trace(tmp_path, app, monkeypatch):
    from profiler import provenance, workspace

    # Exercise the in-process missing-stack path; the snapshot subprocess
    # would ignore the mocked installation and access the real compiler.
    monkeypatch.setattr(workspace, "isolated_default", lambda: False)
    monkeypatch.setattr(provenance, "UPSTREAM", tmp_path / "missing")
    window = Viewer(tmp_path)
    window.show()
    button = window.profile
    values = {
        "experiment": "single_conv",
        "backend": "ttsim",
    }
    assert run_job(button, lambda: button.capture(values, allow_dirty=True)) == 1
    page = button.progress
    assert window.run is None and page.logs.isVisible()
    assert page.detail.text() and page.detail.text() in page.logs.toPlainText()
    assert page.partial.isVisible() and page.cancel.isHidden()
    page.partial.click()
    assert window.run.meta["status"] == "failed"
    assert page.isHidden()
    assert run_job(button, lambda: button.capture({**values, "steps": 0})) == 1
    assert page.detail.isVisible() and page.partial.isHidden()
    assert not page.timer.isActive()
    assert window.runs_button.isEnabled()
    window.runs_button.click()
    assert window.runs_page.isVisible() and page.isHidden()
    window.close()


def test_cancelled_capture_keeps_logs_and_partial_trace(tmp_path, app):
    window = Viewer(tmp_path)
    window.show()
    button = window.profile
    timer = QTimer()
    timer.setInterval(50)

    def cancel():
        if button.path and (button.path / "logs/worker.log").exists():
            timer.stop()
            button.progress.cancel.click()

    timer.timeout.connect(cancel)
    timer.start()
    assert (
        run_job(
            button,
            lambda: button.capture({"experiment": "single_conv", "steps": 500}, allow_dirty=True),
        )
        == 130
    )
    assert json.loads((button.path / "manifest.json").read_text())["cancelled"]
    assert button.progress.phase.text() == "Capture cancelled"
    assert not button.progress.timer.isActive()
    assert button.progress.isVisible() and button.progress.partial.isVisible()
    assert window.run is None
    button.progress.partial.click()
    assert window.run.path == button.path
    assert button.progress.isHidden() and window.vertical.isVisible()
    window.close()


def test_capture_page_phases_and_failure(tmp_path, app):
    window = Viewer(tmp_path)
    window.resize(520, 600)
    window.show()
    page = window.profile.progress
    profile = {"experiment": "tiny_cnn", "backward": "native"}
    window.show_capture(profile)
    assert page.bar.maximum() == 0 and page.timer.isActive()
    page.advance(Progress("Starting worker"))
    assert page.phase.text() == "Starting worker"
    page.advance(
        Progress("step=0 phase=backward", phase="backward", step=0, steps=2, completed=1, total=4)
    )
    app.processEvents()
    assert page.isVisible() and page.logs.isVisible()
    assert page.bar.y() < page.logs.y() and page.logs.height() > page.height() / 2
    assert page.bar.width() == page.logs.width()
    assert window.filters.isHidden() and window.view_controls.isHidden()
    assert page.phase.alignment() == Qt.AlignmentFlag.AlignCenter
    assert page.phase.text() == "Step 1 / 2 · Backward"
    assert (page.bar.value(), page.bar.maximum()) == (1, 4)
    page.advance(Progress("Checking tensors and building reports"))
    error = "TT_FATAL: Reader indices buffer page size 132 exceeds worst-case CB size 64"
    page.finish(1, error)
    assert ERROR in page.bar.styleSheet()
    assert "Backward" in page.phase.text()
    assert page.detail.isVisible() and page.partial.isHidden()
    assert error in page.detail.text() and "matmul" in page.detail.text()
    assert (page.bar.value(), page.bar.maximum()) == (1, 4)
    page.start({**profile, "experiment": "resnet18"})
    page.finish(1, error)
    assert "CPU" in page.detail.text() and "matmul" not in page.detail.text()
    page.start(profile)
    assert page.detail.isHidden() and page.cancel.isEnabled()
    page.finish(2)
    assert AMBER in page.bar.styleSheet()
    assert "Numerical mismatch" in page.phase.text()
    assert page.bar.value() == page.bar.maximum()
    window.close()


def test_capture_live_logs(tmp_path, app):
    window = Viewer(tmp_path)
    window.show()
    window.show_capture({"experiment": "tiny_cnn"})
    page = window.profile.progress
    page.begin(tmp_path)
    app.processEvents()
    (tmp_path / "logs").mkdir()
    worker = tmp_path / "logs/worker.log"
    tracy = tmp_path / "logs/tracy.log"
    worker.write_text("init\n" * 150 + "warn")
    tracy.write_text("Connected\n")
    page.read_logs()
    assert "tracy.log: Connected" in page.logs.toPlainText()
    assert "warn" not in page.logs.toPlainText()
    bar = page.logs.verticalScrollBar()
    assert bar.value() == bar.maximum() > 0
    page.follow.click()
    bar.setValue(2)
    with worker.open("a") as stream:
        stream.write("ing: incomplete\nTT_FATAL: failure\nlast line")
    page.read_logs()
    assert bar.value() == 2
    for text, color in [("warning: incomplete", AMBER), ("TT_FATAL: failure", ERROR)]:
        line = page.logs.document().find(text).block()
        assert line.layout().formats()[0].format.foreground().color().name() == color
    page.follow.click()
    assert bar.value() == bar.maximum()
    page.finish(1, "failure")
    assert page.logs.toPlainText().count("last line") == 1
    page.copy.click()
    assert app.clipboard().text() == page.logs.toPlainText()
    page.clear.click()
    page.read_logs()
    assert not page.logs.toPlainText()
    assert worker.read_text().endswith("last line")
    window.close()
