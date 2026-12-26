"""Edit a profiler-supplied configuration without importing torch or the profiler."""

import math
import shlex
from pathlib import Path

from PySide6.QtWidgets import (
    QApplication,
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


def arguments(profile, output):
    """Produce the same argument vector for QProcess and Copy CLI."""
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
    if "profile" in meta:
        return meta["profile"]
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
    return result


def select(box, value):
    for i in range(box.count()):
        item = box.itemData(i)
        if type(value) is type(item) and item == value:
            box.setCurrentIndex(i)
            return
    raise ValueError(f"Unsupported {box.accessibleName()}: {value!r}")


class ProfileDialog(QDialog):
    def __init__(self, parent, catalog, output, profile=None):
        super().__init__(parent)
        self.setWindowTitle("Duplicate profile" if profile else "New profile")
        self.resize(580, min(670, self.screen().availableGeometry().height() - 60))
        self.catalog, self.output = catalog, output
        self.fields = {}
        self.references = {
            str(p): m
            for p, m in run_choices(output)
            if m.get("backend") == "cpu" and m.get("status") == "completed"
        }
        root = QVBoxLayout(self)
        self.tabs = QTabWidget()
        root.addWidget(self.tabs)
        self.page("Workload")
        self.text("name", "Profile name", "Optional")
        self.choice("experiment", "Model")
        self.choice("backend", "Backend")
        self.choice("reference", "CPU reference", [])
        self.choice("size", "Image size", [])
        self.text("seed", "Seed")
        self.text("steps", "Steps")
        self.choice("backward", "Backward path")
        self.choice("precision", "Input precision")
        self.choice(
            "noc",
            "Capture NoC traffic",
            [False, True],
            "Records transfers and core activity. Adds instrumentation overhead.",
        )
        self.warning = QLabel()
        self.warning.setWordWrap(True)
        self.warning.setObjectName("sub")
        self.form.addRow(self.warning)
        self.page("Compiler")
        self.heading("TT-XLA")
        self.choice(
            "tt_mode",
            "Execution path",
            hint="Metadata carries source IDs through lowering. Default uses the standard executor.",
        )
        stage = ""
        for key, option in catalog["optimizations"].items():
            if stage != option["stage"]:
                stage = option["stage"]
                self.heading(stage)
            self.choice(key, option["label"], [None, *option["choices"]], option["help"])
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
        self.text("tt_python", "TT interpreter", catalog["tt_python"])
        self.text("profiler_program_support_count", "NoC buffer (programs)", "Automatic")
        directory = QLabel(str(output.resolve()))
        directory.setWordWrap(True)
        self.form.addRow("Output", directory)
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
        self.fields["experiment"].currentIndexChanged.connect(self.model_changed)
        self.fields["backend"].currentIndexChanged.connect(self.backend_changed)
        self.fields["reference"].currentIndexChanged.connect(self.reference_changed)
        for key in ("experiment", "noc", "precision", "const_eval", "backward"):
            self.fields[key].currentIndexChanged.connect(self.update_options)
        self.fields["tt_python"].textChanged.connect(self.update_options)
        self.populate(profile or {"version": 1})

    def page(self, name):
        area = QScrollArea()
        area.setWidgetResizable(True)
        body = QWidget()
        self.form = QFormLayout(body)
        self.form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        self.form.setVerticalSpacing(10)
        area.setWidget(body)
        self.tabs.addTab(area, name)

    def heading(self, name):
        heading = QLabel(name)
        heading.setObjectName("heading")
        self.form.addRow(heading)

    def text(self, key, label, placeholder=""):
        edit = QLineEdit()
        edit.setPlaceholderText(placeholder)
        self.fields[key] = edit
        self.form.addRow(label, edit)

    def choice(self, key, label, items=None, hint=""):
        from .window import combo

        box = combo(label)
        box.setMinimumContentsLength(15)
        names = {
            "cpu": "CPU",
            "ttsim": "TT-Sim · Blackhole",
            "none": "Inference only",
            "float32": "FP32",
            "bfloat16": "BF16",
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
        box.setToolTip(hint)
        self.fields[key] = box
        self.form.addRow(label, box)
        self.form.labelForField(box).setToolTip(hint)

    def value(self, key):
        return self.fields[key].currentData()

    def model_changed(self):
        model = self.catalog["models"][self.value("experiment")]
        sizes = self.fields["size"]
        sizes.clear()
        for size in model["sizes"]:
            sizes.addItem(f"{size} × {size}", size)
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
        if meta:
            select(self.fields["size"], meta["size"])
            self.fields["seed"].setText(str(meta["seed"]))
            self.fields["steps"].setText(str(meta["steps"]))
        inference = self.catalog["models"][self.value("experiment")]["forward_only"] or (
            meta is not None and meta.get("backward") == "none"
        )
        backward = self.fields["backward"]
        select(backward, "none" if inference else "native")
        backward.setEnabled(not inference)
        backward.model().item(backward.findData("none")).setEnabled(meta is None or inference)

    def backend_changed(self):
        select(self.fields["precision"], self.catalog["precision"][self.value("backend")])
        self.update_options()

    def update_options(self):
        tt = self.value("backend") == "ttsim"
        warning = ""
        if tt and self.value("backward") == "native":
            warning = (
                "Native 1×1 backward can fail on TT-Sim. Choose matmul to decompose the "
                "gradients, or inference only to skip backward."
            )
        elif (
            tt
            and self.value("experiment") == "single_conv"
            and self.value("backward") == "none"
            and self.value("noc")
        ):
            warning = (
                "The pinned simulator can reject a zero-length NoC write during single_conv "
                "inference. Turn off NoC capture to avoid this error."
            )
        self.warning.setText(warning)
        self.warning.setVisible(bool(warning))
        self.tabs.setTabEnabled(1, tt)
        for key in ("noc", "tt_python", "tt_mode"):
            self.fields[key].setEnabled(tt)
        self.fields["profiler_program_support_count"].setEnabled(tt and self.value("noc"))
        custom = self.fields["tt_python"].text().strip()
        for key, option in self.catalog["optimizations"].items():
            supported = option["supported"] or bool(custom and custom != self.catalog["tt_python"])
            available = supported and (
                key != "const_eval_cpu" or self.value("const_eval") is not False
            )
            self.fields[key].setEnabled(tt and available)
            self.fields[key].setToolTip(
                option["help"] if supported else "Unavailable in the detected TT installation."
            )
        for key, default in self.catalog["tolerances"][self.value("precision")].items():
            self.fields[key].setPlaceholderText(f"Default: {default}")

    def populate(self, profile):
        if not isinstance(profile, dict) or profile.get("version") != 1:
            raise ValueError("Expected a version 1 profile preset")
        unknown = profile.keys() - self.fields.keys() - {"version"}
        if unknown:
            raise ValueError(f"Unknown settings: {', '.join(sorted(unknown))}")
        values = {**self.catalog["defaults"], **profile}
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
        if (
            self.catalog["models"][self.value("experiment")]["forward_only"]
            and self.value("backward") != "none"
        ):
            raise ValueError("This model supports inference only")
        reference = self.references.get(self.value("reference"))
        if reference and (reference.get("backward") == "none") != (
            self.value("backward") == "none"
        ):
            raise ValueError("Reference and candidate must use the same training or inference mode")
        self.message.clear()

    def configuration(self):
        result = {"version": 1}
        for key, field in self.fields.items():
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
            if key in ("name", "tt_python"):
                result[key] = text
            elif key in ("atol", "rtol", "relative_l2"):
                value = float(text)
                if not math.isfinite(value) or value < 0:
                    raise ValueError(f"{key} must be finite and nonnegative")
                result[key] = value
            else:
                value = int(text)
                if key != "seed" and value < 1:
                    raise ValueError(f"{key} must be positive")
                result[key] = value
        return result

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
            QApplication.clipboard().setText(
                shlex.join(["uv", "run", "tt-profile", *arguments(values, self.output)])
            )
            self.message.setText("Command copied")

    def submit(self):
        if values := self.validated():
            python = values.get("tt_python")
            if (
                python
                and python != self.catalog["tt_python"]
                and (
                    QMessageBox.question(
                        self,
                        "Use custom interpreter?",
                        f"Run this executable as the TT interpreter?\n{python}",
                    )
                    != QMessageBox.StandardButton.Yes
                )
            ):
                return
            self.accept()
