"""Edit a profiler-supplied configuration without importing torch or the profiler."""

import json
import math
import shlex
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from tt_trace.artifacts import load, resolve_run, save

from .data import run_choices
from .model_picker import ModelPicker
from .profile_help import PRECISIONS, guidance, set_guidance
from .style import AMBER


def arguments(profile, output):
    """Produce the same argument vector for QProcess and Copy CLI."""
    if "profiles" in profile:
        return ["suite", "--config", "-", "--output", str(output.resolve())]
    args = ["run", profile["experiment"], "--output", str(output.resolve())]
    for key, value in profile.items():
        if key in ("version", "experiment"):
            continue
        flag = key.replace("_", "-")
        if key == "backward" and value == "none":
            args.append("--forward-only")
        elif isinstance(value, bool):
            args.append("--" + ("" if value else "no-") + flag)
        else:
            args.append(f"--{flag}={value}")
    return args


def saved_profile(meta):
    labels = {k: meta[k] for k in ("name", "description") if k in meta}
    if "profile" in meta:
        return {**meta["profile"], **labels}
    # Older manifests used false for both omitted and default accumulation.
    keys = (
        "experiment",
        "backend",
        "precision",
        "steps",
        "backward",
        "tt_mode",
        "noc",
        "profiler_program_support_count",
    )
    result = {"version": 1, **{k: meta[k] for k in keys if meta.get(k) is not None}}
    result.update(meta.get("tolerances", {}))
    if meta.get("fp32_acc"):
        result["fp32_acc"] = True
    if meta.get("reference"):
        result["reference"] = meta["reference"]
    else:
        result.update(seed=meta["seed"], size=meta["size"])
    return {**result, **labels}


def select(box, value):
    for i in range(box.count()):
        item = box.itemData(i)
        if type(value) is type(item) and item == value:
            box.setCurrentIndex(i)
            return
    raise ValueError(f"Unsupported {box.accessibleName()}: {value!r}")


class CompilerField(QWidget):
    """Group the compiler setting, experimental badge and reset action."""

    def __init__(self, box, option, default):
        super().__init__()
        self.box, self.option, self.default = box, option, default
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(box, 1)
        if option.get("experimental"):
            badge = QLabel("Experimental")
            badge.setStyleSheet(f"color:{AMBER}; font-size:11px; font-weight:600")
            row.addWidget(badge)
        self.reset = QPushButton("Reset")
        self.reset.setAutoDefault(False)
        self.reset.setAccessibleName(f"Reset {option['label']}")
        self.reset.setToolTip(f"Modified · Reset to {box.itemText(box.findData(default))}")
        self.reset.clicked.connect(self.restore)
        row.addWidget(self.reset)

    def restore(self):
        select(self.box, self.default)

    @property
    def modified(self):
        return self.box.currentData() != self.default

    def refresh(self, label, reason, inference, custom):
        option = self.option
        self.reset.setVisible(self.modified and not reason)
        self.box.setEnabled(not reason)

        status = " · Experimental" if option.get("experimental") else ""
        if self.modified and not reason:
            status += " · Modified"
        # Older version 1 catalogues supply only the short description.
        advice = option.get("recommendation")
        if inference:
            advice = option.get("inference_recommendation") or advice
        note = ""
        if custom and self.default is None and not reason:
            note = "The profiler checks custom interpreter support when the run starts."
        set_guidance(
            self.box,
            label,
            option["help"],
            option.get("tradeoff"),
            option.get("measure"),
            advice if not reason else "",
            note,
            reason=reason,
            status=status,
        )


class ProfileDialog(QDialog):
    def __init__(self, parent, catalog, output, profile=None):
        super().__init__(parent)
        self.setWindowTitle("Duplicate profile" if profile else "New profile")
        self.resize(750, min(830, self.screen().availableGeometry().height() - 60))
        self.catalog, self.output = catalog, output
        self.fields = {}
        self.explicit_timeout = False
        self.labels = {}
        self.tt_noc = True
        self.references = {
            str(p): m
            for p, m in run_choices(output)
            if m.get("backend") == "cpu" and m.get("status") == "completed"
        }
        root = QVBoxLayout(self)
        self.tabs = QTabWidget()
        root.addWidget(self.tabs)
        self.page("Workload")
        self.workload = self.form
        self.text("name", "Profile name", "Optional")
        self.text("description", "Description", "What changed?")
        self.choice("backend", "Backend")
        self.multi = QCheckBox("Select multiple models")
        self.multi.setEnabled(bool(catalog.get("benchmarks")))
        self.form.addRow(self.multi)
        self.picker = ModelPicker(catalog, output)
        self.form.addRow(self.picker)
        self.choice("experiment", "Model")
        model_box = self.fields["experiment"]
        internal = model_box.findData("single_conv")
        if internal >= 0 and catalog.get("benchmarks"):
            model_box.view().setRowHidden(internal, True)
        self.choice("reference", "CPU reference", [])
        self.choice("size", "Image size", [])
        self.text("seed", "Seed")
        self.text("steps", "Measured steps")
        self.text("warmup", "Warm-up steps", "0")
        self.choice("backward", "Backward path")
        self.choice("precision", "Input precision")
        self.choice("noc", "Capture NoC traffic", [False, True])
        self.warning = QLabel()
        self.warning.setWordWrap(True)
        self.warning.setObjectName("sub")
        self.form.addRow(self.warning)
        self.page("Compiler")
        self.compiler = {}
        self.compiler_notice = QLabel(
            "Select TT-Sim on the Workload tab to edit compiler settings."
        )
        self.compiler_notice.setWordWrap(True)
        self.form.addRow(self.compiler_notice)
        self.reset_compiler = QPushButton("Reset compiler settings")
        self.reset_compiler.setAutoDefault(False)
        self.reset_compiler.clicked.connect(self.restore_compiler)
        self.heading("TT-XLA", self.reset_compiler)
        execution = {
            "label": "Execution path",
            "help": (
                "Metadata: the legacy TT-XLA interpreter tags operations so the viewer can "
                "link device dispatches to PyTorch source lines.\n"
                "Default: the standard TT-XLA executor omits those tags. "
                "Some dispatches may lack a source link."
            ),
        }
        self.choice("tt_mode", execution["label"], compiler=execution)
        stage = ""
        for key, option in catalog["optimizations"].items():
            if stage != option["stage"]:
                stage = option["stage"]
                self.heading(stage)
            self.choice(key, option["label"], [None, *option["choices"]], compiler=option)
        self.page("Checks && runtime")
        self.heading("Numerical limits")
        for key, label in [
            ("atol", "Absolute"),
            ("rtol", "Relative"),
            ("relative_l2", "Relative L2"),
        ]:
            self.text(key, label)
        self.heading("Execution")
        self.text("timeout", "Timeout (seconds)")
        self.text("tt_python", "TT interpreter", "Automatic · verified source build")
        self.text("profiler_program_support_count", "NoC buffer (programs)", "Automatic")
        self.directory = QLabel(str(output.resolve()))
        self.directory.setWordWrap(True)
        self.add_row("output", "Output", self.directory)
        self.source = QLabel()
        self.source.setTextFormat(Qt.TextFormat.PlainText)
        self.source.setWordWrap(True)
        self.source.setObjectName("sub")
        root.addWidget(self.source)
        self.allow_dirty = QCheckBox("Allow dirty working trees for this run")
        self.allow_dirty.setToolTip(
            "Saves tracked diffs and fingerprints of untracked files. Check patches before sharing."
        )
        root.addWidget(self.allow_dirty)
        self.message = QLabel()
        self.message.setWordWrap(True)
        root.addWidget(self.message)
        actions = QHBoxLayout()
        root.addLayout(actions)
        for label, slot in [
            ("Load preset", self.read),
            ("Save preset", self.write),
            ("Copy CLI", self.copy),
            ("Cancel", self.reject),
            ("Run profile", self.submit),
        ]:
            if label == "Cancel":
                actions.addStretch()
            button = QPushButton(label)
            button.setAutoDefault(False)
            button.clicked.connect(slot)
            actions.addWidget(button)
        button.setDefault(True)
        self.submit_button = button
        self.multi.toggled.connect(self.mode_changed)
        self.allow_dirty.toggled.connect(self.update_source)
        self.fields["experiment"].currentIndexChanged.connect(self.model_changed)
        self.fields["backend"].currentIndexChanged.connect(self.backend_changed)
        self.fields["reference"].currentIndexChanged.connect(self.reference_changed)
        for key in ("experiment", "reference", "noc", "precision", "backward", *self.compiler):
            self.fields[key].currentIndexChanged.connect(self.update_options)
        self.fields["tt_python"].textChanged.connect(self.update_options)
        if profile is None:
            profile = {"version": 1, "backend": "ttsim", "noc": True}
        self.populate(profile)

    def mode_changed(self):
        multi = self.multi.isChecked()
        self.workload.setRowVisible(self.picker, multi)
        for k in ("experiment", "reference", "size", "steps", "backward"):
            self.workload.setRowVisible(self.fields[k], not multi)
        if multi:
            select(self.fields["reference"], None)
        self.update_options()

    def update_source(self):
        tt = self.value("backend") == "ttsim"
        source = self.catalog.get("source", {})
        labels, details, dirty, missing = [], [], [], []
        for name, info in source.get("repositories", {}).items():
            if not tt and name != "workbench":
                continue
            if "error" in info:
                missing.append(name)
                details.append(info["error"])
                continue
            if info["dirty"]:
                dirty.append(name)
            labels.append(f"{name} {info['commit'][:8]}{' *' if info['dirty'] else ''}")
            details.append(
                f"{name} · {info['branch'] or 'detached'} · {info['commit']} · {info['subject']}"
            )
        if missing:
            labels.append(f"Missing checkout: {', '.join(missing)}")
        if tt and source:
            labels.append(source["build"])
        self.source.setText("   ·   ".join(labels))
        self.source.setToolTip("\n".join(details))
        self.allow_dirty.setVisible(bool(dirty))
        self.submit_button.setEnabled(not missing and (not dirty or self.allow_dirty.isChecked()))
        self.submit_button.setText(
            "Build and run" if tt and source.get("build", "").startswith("Build") else "Run profile"
        )

    def page(self, name):
        area = QScrollArea()
        area.setWidgetResizable(True)
        body = QWidget()
        self.form = QFormLayout(body)
        self.form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        self.form.setVerticalSpacing(10)
        area.setWidget(body)
        self.tabs.addTab(area, name)

    def heading(self, name, action=None):
        heading = QLabel(name)
        heading.setObjectName("heading")
        if action is None:
            self.form.addRow(heading)
        else:
            row = QHBoxLayout()
            row.addWidget(heading)
            row.addStretch()
            row.addWidget(action)
            self.form.addRow(row)

    def add_row(self, key, label, widget):
        self.form.addRow(label, widget)
        self.labels[key] = self.form.labelForField(widget)

    def text(self, key, label, placeholder=""):
        edit = QLineEdit()
        edit.setAccessibleName(label)
        edit.setPlaceholderText(placeholder)
        self.fields[key] = edit
        self.add_row(key, label, edit)

    def choice(self, key, label, items=None, compiler=None):
        from .window import combo

        box = combo(label)
        box.setToolTip("")
        box.setMinimumContentsLength(15)
        names = {
            "cpu": "CPU",
            "ttsim": "TT-Sim · Blackhole",
            "none": "Inference only",
            **PRECISIONS,
            None: "Compiler default",
        }
        if key == "optimization_level":
            names.update(
                {
                    0: "0 · Baseline",
                    1: "1 · Optimizer and fusion",
                    2: "2 · Also optimize memory layouts",
                }
            )
        for value in self.catalog["choices"][key] if items is None else items:
            title = (
                ("On" if value else "Off") if type(value) is bool else names.get(value, str(value))
            )
            box.addItem(title, value)
        self.fields[key] = box
        if compiler:
            field = CompilerField(box, compiler, self.catalog["defaults"].get(key))
            self.compiler[key] = field
            self.add_row(key, label, field)
            self.labels[key].setBuddy(box)
        else:
            self.add_row(key, label, box)

    def restore_compiler(self):
        for field in self.compiler.values():
            field.restore()

    def value(self, key):
        return self.fields[key].currentData()

    def model_changed(self):
        model = self.catalog["models"][self.value("experiment")]
        sizes = self.fields["size"]
        sizes.clear()
        self.labels["size"].setText("Input features" if model.get("vector") else "Image size")
        for size in model["sizes"]:
            sizes.addItem(str(size) if model.get("vector") else f"{size} × {size}", size)
        refs = self.fields["reference"]
        refs.clear()
        refs.addItem("Generate eager CPU reference", None)
        for path, meta in self.references.items():
            if meta["experiment"] == self.value("experiment"):
                refs.addItem(Path(path).name, path)
        self.reference_changed()

    def reference_changed(self):
        meta = self.references.get(self.value("reference"))
        for key in ("size", "seed"):
            self.fields[key].setEnabled(meta is None)
        set_guidance(
            self.fields["size"],
            self.labels["size"],
            reason="The selected CPU reference supplies the image size." if meta else "",
        )
        if meta:
            select(self.fields["size"], meta["size"])
            self.fields["seed"].setText(str(meta["seed"]))
            self.fields["steps"].setText(str(meta.get("measured_steps", meta["steps"])))
        model = self.catalog["models"][self.value("experiment")]
        paths = model.get("backward_paths", self.catalog["choices"]["backward"])
        default = paths[0]
        if meta:
            default = "none" if meta.get("backward") == "none" else "native"
        backward = self.fields["backward"]
        for i in range(backward.count()):
            path = backward.itemData(i)
            allowed = path in paths and (not meta or (path == "none") == (default == "none"))
            backward.model().item(i).setEnabled(allowed)
        select(backward, "none" if model["forward_only"] else default)

    def backend_changed(self):
        select(self.fields["noc"], self.value("backend") == "ttsim" and self.tt_noc)
        select(self.fields["precision"], self.catalog["precision"][self.value("backend")])
        self.update_options()

    def update_options(self):
        self.update_source()
        tt = self.value("backend") == "ttsim"
        if tt:
            self.tt_noc = self.value("noc")
        timeout = self.fields["timeout"]
        if not self.explicit_timeout and not timeout.isModified():
            seconds = self.catalog["defaults"]["timeout"]
            if tt and self.value("backward") != "none":
                model = self.catalog["models"][self.value("experiment")]
                seconds = model.get("tt_training_timeout", seconds)
            timeout.setText(str(seconds))
        warning = ""
        if tt and self.value("backward") == "native" and self.value("experiment") == "resnet18":
            warning = (
                "ResNet-18 backward is experimental on TT-Sim. The pinned runtime can exceed "
                "a kernel buffer limit. Use CPU to validate gradients or select Inference only."
            )
        elif (
            tt
            and self.value("backward") == "native"
            and self.value("experiment") in ("tiny_cnn", "single_conv")
        ):
            warning = (
                "Native 1×1 backward can fail on TT-Sim. Choose matmul to decompose the "
                "gradients, or inference only to skip backward."
            )
        if self.multi.isChecked():
            warning = (
                "Training on TT-Sim is experimental. Only Tiny CNN supports matmul backward."
                if tt
                else ""
            )
        self.warning.setText(warning)
        self.warning.setVisible(bool(warning))
        self.compiler_notice.setVisible(not tt)
        self.update_profile_fields()
        python = self.fields["tt_python"].text().strip()
        custom = bool(python and python != self.catalog["tt_python"])
        for key, field in self.compiler.items():
            reason = ""
            if not tt:
                reason = self.compiler_notice.text()
            elif not custom and not field.option.get("supported", True):
                reason = "The detected TT installation does not expose this option."
            elif key == "const_eval_cpu" and self.value("const_eval") is False:
                reason = "Constant evaluation is Off. Select On or Compiler default first."
            field.refresh(self.labels[key], reason, self.value("backward") == "none", custom)
        self.reset_compiler.setEnabled(tt and any(f.modified for f in self.compiler.values()))
        for key, default in self.catalog["tolerances"][self.value("precision")].items():
            self.fields[key].setPlaceholderText(f"Default: {default}")

    def update_profile_fields(self):
        model, backend = self.value("experiment"), self.value("backend")
        reference = self.references.get(self.value("reference"))
        disabled = {}
        if self.catalog["models"][model]["forward_only"]:
            disabled["backward"] = "This model supports inference only."
        elif reference and reference.get("backward") == "none":
            disabled["backward"] = "The selected CPU reference is for inference only."
        if backend != "ttsim":
            disabled["noc"] = disabled["tt_python"] = "Select TT-Sim on the Workload tab."
        if backend != "ttsim" or not self.value("noc"):
            disabled["profiler_program_support_count"] = (
                "Select TT-Sim and turn on Capture NoC traffic on the Workload tab."
            )
        tips = guidance(
            self.catalog, model, backend, self.value("precision"), self.value("backward"), reference
        )
        for key, description in tips.items():
            reason = disabled.get(key, "")
            field = self.directory if key == "output" else self.fields[key]
            field.setEnabled(not reason)
            if key == "backward" and reason:
                description = ""
            set_guidance(field, self.labels[key], description, reason=reason)

    def populate(self, profile):
        if not isinstance(profile, dict) or profile.get("version") != 1:
            raise ValueError("Expected a version 1 profile preset")
        self.allow_dirty.setChecked(False)
        multi = "profiles" in profile
        if multi:
            profile = self.picker.populate(profile)
        else:
            self.picker.overrides.clear()
            self.picker.retry_of = None
        unknown = profile.keys() - self.fields.keys() - {"version"}
        if unknown:
            raise ValueError(f"Unknown settings: {', '.join(sorted(unknown))}")
        values = {**self.catalog["defaults"], **profile}
        self.explicit_timeout = "timeout" in profile
        if profile.get("reference"):
            path = resolve_run(self.output, profile["reference"])
            meta = load(path / "manifest.json")
            if meta.get("backend") != "cpu" or meta.get("status") != "completed":
                raise ValueError("Choose a completed CPU reference")
            self.references[str(path)] = meta
            values["reference"] = str(path)
            values.setdefault("experiment", self.references[str(path)]["experiment"])
            if "size" in profile or "seed" in profile:
                raise ValueError("A reference already supplies size and seed")
        for key, field in self.fields.items():
            if isinstance(field, QLineEdit):
                field.setText(str(values.get(key, "")))
        for key in ("experiment", "backend"):
            select(self.fields[key], values.get(key, self.catalog["choices"][key][0]))
        self.model_changed()
        self.backend_changed()
        select(self.fields["reference"], values.get("reference"))
        if "steps" in profile:
            self.fields["steps"].setText(str(profile["steps"]))
        for key in ("size", "backward", "precision", "tt_mode"):
            if key in values:
                select(self.fields[key], values[key])
        select(self.fields["noc"], values.get("noc", False))
        for key in self.catalog["optimizations"]:
            select(self.fields[key], values.get(key))
        self.update_options()
        for key in profile.keys() & self.fields.keys():
            if (
                not self.fields[key].isEnabled()
                and key != "backward"
                and not (key == "noc" and not profile[key])
            ):
                raise ValueError(f"Setting unavailable for this configuration: {key}")
        model = self.catalog["models"][self.value("experiment")]
        if model["forward_only"] and self.value("backward") != "none":
            raise ValueError("This model supports inference only")
        if self.value("backward") not in model.get(
            "backward_paths", self.catalog["choices"]["backward"]
        ):
            raise ValueError("Unsupported backward path for this model")
        reference = self.references.get(self.value("reference"))
        if reference and (reference.get("backward") == "none") != (
            self.value("backward") == "none"
        ):
            raise ValueError("Reference and candidate must use the same training or inference mode")
        self.message.clear()
        self.multi.setChecked(multi)
        self.mode_changed()

    def configuration(self):
        result = {"version": 1}
        for key, field in self.fields.items():
            if self.multi.isChecked() and (
                key in ("experiment", "reference", "size", "steps", "backward")
                or (key == "timeout" and not field.isModified() and not self.explicit_timeout)
            ):
                continue
            if not field.isEnabled() and key != "backward":
                continue
            if isinstance(field, QComboBox):
                value = field.currentData()
                if value is not None:
                    result[key] = value
                continue
            text = field.text().strip()
            if not text and key not in ("steps", "seed", "timeout"):
                continue
            if key in ("name", "tt_python", "description"):
                result[key] = text
            elif key in ("atol", "rtol", "relative_l2"):
                value = float(text)
                if not math.isfinite(value) or value < 0:
                    raise ValueError(f"{key} must be finite and nonnegative")
                result[key] = value
            else:
                value = int(text)
                if key == "warmup" and value < 0:
                    raise ValueError("Warm-up steps must be nonnegative")
                if key not in ("seed", "warmup") and value < 1:
                    raise ValueError(f"{key} must be positive")
                result[key] = value
        return self.picker.configuration(result) if self.multi.isChecked() else result

    def validated(self):
        try:
            return self.configuration()
        except ValueError as exc:
            self.message.setText(str(exc))
            return None

    def read(self):
        path, _ = QFileDialog.getOpenFileName(self, "Load profile", "", "Profiles (*.json)")
        if path:
            previous = self.validated()
            try:
                self.populate(load(Path(path)))
            except (OSError, KeyError, TypeError, ValueError) as exc:
                if previous:
                    self.populate(previous)
                self.message.setText(str(exc))

    def write(self):
        if values := self.validated():
            path, _ = QFileDialog.getSaveFileName(
                self, "Save profile", "profile.json", "Profiles (*.json)"
            )
            if path:
                try:
                    save(Path(path), values)
                    self.message.setText("Preset saved")
                except OSError as exc:
                    self.message.setText(str(exc))

    def copy(self):
        if values := self.validated():
            args = ["uv", "run", "tt-profile", *arguments(values, self.output)]
            if self.allow_dirty.isChecked():
                args.append("--allow-dirty")
            command = shlex.join(args)
            if "profiles" in values:
                command = shlex.join(["printf", "%s\\n", json.dumps(values)]) + " | " + command
            QApplication.clipboard().setText(command)
            self.message.setText("Command copied")

    def submit(self):
        if not self.submit_button.isEnabled():
            self.message.setText("Check source status and confirm any uncommitted changes.")
            return
        if values := self.validated():
            python = values.get("profiles", [values])[0].get("tt_python")
            if python and (
                QMessageBox.question(
                    self,
                    "Use custom interpreter?",
                    f"Run this executable as the TT interpreter?\n{python}",
                )
                != QMessageBox.StandardButton.Yes
            ):
                return
            self.accept()
