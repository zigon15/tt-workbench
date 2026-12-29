"""Select workloads and preserve per-model settings when editing a suite."""

from PySide6.QtCore import QSignalBlocker, Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QGridLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from tt_explorer.profiling.help import FIDELITIES, PRECISIONS, XLA_MODE_HELP, XLA_MODE_LABEL
from tt_explorer.ui.controls import combo, select
from tt_trace.artifacts import load, suite_key
from tt_trace.benchmarks import XLA_MODES


class VariantDialog(QDialog):
    """Edit a suite row or create another run with its current settings."""

    def __init__(self, picker, experiment, profile, current=None):
        super().__init__(picker)
        self.picker, self.experiment, self.current = picker, experiment, current
        title = picker.catalog["models"][experiment]["title"]
        self.setWindowTitle(f"{'Run options' if current else 'Add run'} · {title}")
        self.setMinimumWidth(410)
        layout = QVBoxLayout(self)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        body = QWidget()
        form = QFormLayout(body)
        scroll.setWidget(body)
        layout.addWidget(scroll)
        self.resize(580, min(820, self.screen().availableGeometry().height() - 50))
        self.name = QLineEdit(profile.get("variant", ""))
        if current == experiment:
            self.name.hide()
        else:
            self.name.setPlaceholderText("e.g. hifi3")
            self.name.setAccessibleName("Variant name")
            self.name.setToolTip(
                "Use 1–64 letters, digits, _ or -, starting with a letter or digit."
            )
            self.name.selectAll()
            form.addRow("Variant name", self.name)
        self.options = {}
        backend = profile.get("backend", "cpu")
        precision = combo("Input precision")
        crank = profile.get("frontend") == "crank"
        for value in ["bfloat16"] if crank else picker.catalog["choices"]["precision"]:
            precision.addItem(PRECISIONS.get(value, value), value)
        select(precision, profile.get("precision", picker.catalog["precision"][backend]))
        self.options["precision"] = precision
        form.addRow("Input precision", precision)
        if backend == "ttsim" and not crank:
            path = combo(XLA_MODE_LABEL)
            path.setToolTip(XLA_MODE_HELP)
            for value in picker.catalog["choices"]["tt_mode"]:
                path.addItem(XLA_MODES[value], value)
            select(path, profile.get("tt_mode", picker.catalog["defaults"]["tt_mode"]))
            self.options["tt_mode"] = path
            form.addRow(XLA_MODE_LABEL, path)
        if backend == "ttsim" and (not crank or profile.get("execution", "eager") != "eager"):
            for key, spec in picker.catalog["optimizations"].items():
                if crank and key != "optimization_level":
                    continue
                box = combo(spec["label"])
                box.addItem("Compiler default", None)
                for value in spec["choices"]:
                    text = ("On" if value else "Off") if type(value) is bool else str(value)
                    if key == "math_fidelity":
                        text = FIDELITIES.get(value, text)
                    box.addItem(text, value)
                select(box, profile.get(key))
                hint = spec["help"]
                if patch := spec.get("requires_patch"):
                    hint += f"\nRequires suite patch: {patch}."
                box.setToolTip(hint)
                form.addRow(spec["label"], box)
                self.options[key] = box
        if "const_eval" in self.options:
            const = self.options["const_eval"]
            cpu = self.options["const_eval_cpu"]
            const.currentIndexChanged.connect(
                lambda: cpu.setEnabled(const.currentData() is not False)
            )
            cpu.setEnabled(const.currentData() is not False)
        self.error = QLabel()
        self.error.setWordWrap(True)
        layout.addWidget(self.error)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.button(QDialogButtonBox.Ok).setText("Apply" if current else "Add run")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def accept(self):
        if self.current == self.experiment:
            super().accept()
            return
        try:
            key = suite_key(self.experiment, self.name.text().strip())
            if key != self.current and key in self.picker.rows:
                raise ValueError("This model already has that variant.")
        except ValueError as exc:
            self.error.setText(str(exc))
            return
        super().accept()


class ModelPicker(QWidget):
    options_changed = Signal()

    def __init__(self, catalog, output, form_values):
        super().__init__()
        self.catalog = catalog
        self.rows = {}
        self.overrides = {}
        self.form_values = form_values
        self.variant_buttons = {}
        self.row_actions = {}
        self.option_keys = ("precision", "tt_mode", *catalog["optimizations"])
        self.row_options = {}
        self.setStyleSheet("QComboBox { padding-left:5px; padding-right:12px; }")
        grid = QGridLayout(self)
        grid.setContentsMargins(0, 0, 0, 0)
        self.models = QGridLayout()
        self.models.setHorizontalSpacing(3)
        self.models.setColumnStretch(0, 1)
        grid.addLayout(self.models, 0, 0, 1, 4)
        for col, title in enumerate(("Models", "Input", "Passes", "Steps")):
            self.models.addWidget(QLabel(title), 0, col)
        self.models.itemAtPosition(0, 3).widget().setToolTip("Measured steps per model")
        self.fidelity_header = QLabel("Math fidelity")
        self.fidelity_header.setToolTip(
            "Default uses the compiler setting (currently HiFi4). TTNN auto lets each operation "
            "choose. Set Compiler → Math fidelity to change all rows."
        )
        self.models.addWidget(self.fidelity_header, 0, 4)
        self.models.addWidget(QLabel("Run options"), 0, 5, 1, 3)
        for name in catalog["benchmarks"]:
            self.add_row(name)
        bottom = 1
        for i, title in enumerate(("Select all", "Clear")):
            button = QPushButton(title)
            button.setAutoDefault(False)
            button.clicked.connect(lambda _, value=i == 0: self.choose(value))
            grid.addWidget(button, bottom, i)
        self.workers = QComboBox()
        default = catalog["default_workers"]
        self.workers.addItem(f"Auto · up to {default}", "auto")
        self.workers.setToolTip(
            "Maximum simultaneous captures within the memory budget. Heavy TT-Sim training "
            "runs alone. Choose one worker for final verification and host timings."
        )
        for n in range(1, max(catalog["adaptive_workers"], len(self.rows)) + 1):
            self.workers.addItem(str(n), n)
        if self.rows:
            select(self.workers, min(default, len(self.rows)))
        grid.addWidget(QLabel("Concurrent workers"), bottom + 1, 0)
        grid.addWidget(self.workers, bottom + 1, 1)
        self.continue_on_error = QCheckBox("Continue after failure")
        self.continue_on_error.setChecked(True)
        grid.addWidget(self.continue_on_error, bottom + 1, 2, 1, 2)
        self.adaptive = QCheckBox("Adaptive workers")
        self.adaptive.setToolTip(
            "Use live RAM and historical peaks to start queued workers gradually. "
            "Concurrent workers remains a hard cap. Heavy training still runs alone."
        )
        self.ram_target = QSpinBox()
        self.ram_target.setAccessibleName("RAM target")
        self.ram_target.setRange(1, 90)
        self.ram_target.setSuffix("%")
        self.ram_target.setValue(catalog["default_ram_target"])
        self.ram_target.setEnabled(False)
        self.adaptive.toggled.connect(self.adaptive_changed)
        self.explicit_workers = False
        self.workers.activated.connect(self.mark_workers)
        grid.addWidget(self.adaptive, bottom + 2, 0, 1, 2)
        grid.addWidget(QLabel("RAM target"), bottom + 2, 2)
        grid.addWidget(self.ram_target, bottom + 2, 3)
        self.baseline = QComboBox()
        self.baseline.setMinimumContentsLength(18)
        self.baseline.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self.baseline.addItem("No baseline", None)
        for path in sorted(output.glob("suites/*/suite.json"), reverse=True):
            try:
                meta = load(path)
                if meta.get("status") != "running":
                    self.baseline.addItem(
                        f"{meta.get('name') or 'Suite'} · {path.parent.name}", path.parent.name
                    )
            except (ValueError, OSError, AttributeError):
                continue
        grid.addWidget(QLabel("Compare against"), bottom + 3, 0)
        grid.addWidget(self.baseline, bottom + 3, 1, 1, 3)
        self.initial = {}
        self.retry_of = None

    def mark_workers(self):
        self.explicit_workers = True

    def adaptive_changed(self, enabled):
        self.ram_target.setEnabled(enabled)
        limit = self.catalog["adaptive_workers" if enabled else "default_workers"]
        self.workers.setItemText(0, f"Auto · up to {limit}")
        if not self.explicit_workers and self.workers.currentData() != "auto":
            select(self.workers, limit)

    def add_row(self, experiment, variant=None):
        name = suite_key(experiment, variant)
        spec = self.catalog["models"][experiment]
        title = spec["title"] + (f" · {variant}" if variant else "")
        check = QCheckBox(title)
        check.setAccessibleName(title)
        check.setToolTip(title)
        if variant and check.fontMetrics().horizontalAdvance(title) > 144:
            label = check.fontMetrics().elidedText(variant, Qt.TextElideMode.ElideMiddle, 120)
            check.setText(f"  ↳ {label}")
        size, mode = combo("Input"), combo("Passes")
        size.setMinimumWidth(104)
        mode.setMinimumWidth(126)
        if spec["vector"]:
            size.setToolTip("Input features")
            size.short_names = {n: str(n) for n in spec["sizes"]}
        steps = QSpinBox()
        steps.setRange(1, 1 if experiment == "batchnorm_check" else 100000)
        steps.setValue(self.catalog["defaults"]["steps"])
        for n in spec["sizes"]:
            size.addItem(f"{n} features" if spec["vector"] else f"{n} × {n}", n)
        for path in spec["backward_paths"]:
            mode.addItem("Inference" if path == "none" else f"Train · {path}", path)
        mode.setCurrentIndex(max(0, mode.findData("native")))
        fidelity = combo("Math fidelity")
        fidelity.setMinimumWidth(108)
        fidelity.addItem("Default", None)
        option = self.catalog["optimizations"].get("math_fidelity", {})
        for value in option.get("choices", ()):
            fidelity.addItem(FIDELITIES.get(value, value), value)
        fidelity.setToolTip(self.fidelity_header.toolTip() + "\n" + option.get("help", ""))
        fidelity.setHidden(self.fidelity_header.isHidden())
        self.rows[name] = (check, size, mode, steps, fidelity)
        self.row_options[name] = {}
        row = self.models.rowCount()
        for col, field in enumerate(self.rows[name]):
            self.models.addWidget(field, row, col)
            if col:
                field.setAccessibleName(
                    f"{title} · {self.models.itemAtPosition(0, col).widget().text()}"
                )
                check.toggled.connect(
                    lambda on, widget=field, locked=col in (1, 2): widget.setEnabled(
                        on and not (locked and self.overrides.get(name, {}).get("reference"))
                    )
                )
                field.setEnabled(False)
        edit = QPushButton("Options…")
        edit.setAutoDefault(False)
        edit.setAccessibleName(f"Run options · {title}")
        edit.setToolTip("Set input precision and compiler options for this run")
        edit.clicked.connect(lambda: self.edit_variant(experiment, name))
        add = QToolButton()
        add.setText("+")
        add.setAccessibleName(f"Add run · {title}")
        add.setToolTip("Add another run of this model, starting with these settings")
        add.clicked.connect(lambda: self.edit_variant(experiment, source=name))
        actions = [edit, add]
        if variant:
            remove = QToolButton()
            remove.setText("×")
            remove.setAccessibleName(f"Remove run · {title}")
            remove.setToolTip("Remove this copy from the setup. Saved runs are unchanged.")
            remove.clicked.connect(lambda: self.remove_variant(name))
            actions.append(remove)
        self.row_actions[name] = actions
        self.variant_buttons[name] = edit if variant else add
        for column, control in enumerate(actions, 5):
            self.models.addWidget(control, row, column)
        if variant:
            self.group_rows()
        check.setChecked(True)
        check.toggled.connect(lambda: self.options_changed.emit())
        fidelity.currentIndexChanged.connect(lambda: self.options_changed.emit())
        return self.rows[name]

    def group_rows(self):
        """Keep copies next to their model, including after a preset reload."""
        ranks = {model: i for i, model in enumerate(self.catalog["models"])}
        order = sorted(self.rows, key=lambda name: ranks[name.partition("--")[0]])
        self.rows = {name: self.rows[name] for name in order}
        for row, name in enumerate(order, 1):
            for column, widget in enumerate((*self.rows[name], *self.row_actions[name])):
                self.models.removeWidget(widget)
                self.models.addWidget(widget, row, column)

    def show_fidelity(self, enabled):
        self.fidelity_header.setVisible(enabled)
        for *_, box in self.rows.values():
            box.setVisible(enabled)

    def set_row_options(self, name, profile):
        self.row_options[name] = {
            k: profile[k]
            for k in self.option_keys
            if profile.get(k) is not None and k != "math_fidelity"
        }
        with QSignalBlocker(self.rows[name][4]):
            select(self.rows[name][4], profile.get("math_fidelity"))

    def set_shared(self, key, value):
        """Apply an explicit edit, including a reset to the compiler default."""
        for name, settings in self.row_options.items():
            if key == "math_fidelity":
                with QSignalBlocker(self.rows[name][4]):
                    select(self.rows[name][4], value)
            elif value is None:
                settings.pop(key, None)
            else:
                settings[key] = value

    def selected_values(self, key, backend):
        default = self.catalog["defaults"].get(key)
        if key == "precision":
            default = self.catalog["precision"][backend]
        return {
            row[4].currentData()
            if key == "math_fidelity"
            else self.row_options[name].get(key, default)
            for name, row in self.rows.items()
            if row[0].isChecked()
        }

    def remove_variant(self, name):
        if name in self.catalog["benchmarks"]:
            raise ValueError("Only added runs can be removed")
        for field in (*self.rows.pop(name), *self.row_actions.pop(name)):
            self.models.removeWidget(field)
            field.hide()
            field.deleteLater()
        self.variant_buttons.pop(name)
        self.overrides.pop(name, None)
        self.row_options.pop(name)
        self.options_changed.emit()

    def edit_variant(self, experiment, current=None, *, source=None):
        source = source or current or experiment
        try:
            base = self.form_values()
        except ValueError:
            QMessageBox.warning(self, "Invalid settings", "Check the numeric fields first.")
            return
        profile = self.row_profile(source, base)
        if current is None:
            number = 2
            while suite_key(experiment, f"run-{number}") in self.rows:
                number += 1
            profile["variant"] = f"run-{number}"
        dialog = VariantDialog(self, experiment, profile, current)
        dialog.finished.connect(dialog.deleteLater)
        if not dialog.exec():
            return
        variant = dialog.name.text().strip() if current != experiment else None
        name = suite_key(experiment, variant)
        if current != name:
            check, size, mode, steps, _ = self.rows[source]
            new_check, new_size, new_mode, new_steps, _ = self.add_row(experiment, variant)
            select(new_size, size.currentData())
            select(new_mode, mode.currentData())
            new_steps.setValue(steps.value())
            if source in self.overrides:
                self.overrides[name] = {**self.overrides[source], "variant": variant}
            if profile.get("reference"):
                new_size.setEnabled(False)
                new_mode.setEnabled(False)
            if current:
                new_check.setChecked(check.isChecked())
                self.remove_variant(current)
        for key, box in dialog.options.items():
            if box.currentData() is None or not box.isEnabled():
                profile.pop(key, None)
            else:
                profile[key] = box.currentData()
        self.set_row_options(name, profile)
        self.options_changed.emit()

    def choose(self, checked):
        for check, *_ in self.rows.values():
            check.setChecked(checked)

    def clear_overrides(self, profile):
        for name in list(self.rows):
            if name not in self.catalog["benchmarks"]:
                self.remove_variant(name)
        for name in self.overrides:
            check, size, mode, *_ = self.rows[name]
            size.setEnabled(check.isChecked())
            mode.setEnabled(check.isChecked())
        self.overrides.clear()
        for name in self.rows:
            self.set_row_options(name, profile)
        self.initial.clear()
        self.retry_of = None
        self.explicit_workers = False
        self.adaptive.setChecked(False)

    def populate(self, suite, resolved):
        profiles = suite["profiles"]
        for spec in resolved:
            if spec.experiment not in self.rows:
                # Diagnostics appear in the picker only when explicitly loaded.
                continue
            steps = self.rows[spec.experiment][3]
            if not steps.minimum() <= spec.steps <= steps.maximum():
                raise ValueError(f"Invalid step count for {spec.experiment}")
        self.clear_overrides(profiles[0])
        self.choose(False)
        self.retry_of = suite.get("retry_of")
        self.mixed = sorted(
            key
            for key in set().union(*profiles)
            - {"experiment", "variant", "size", "steps", "backward", *self.option_keys}
            if any(p.get(key) != profiles[0].get(key) for p in profiles)
        )
        for p, spec in zip(profiles, resolved, strict=True):
            name = spec.key
            if spec.experiment not in self.rows:
                self.add_row(spec.experiment)
            if spec.variant:
                self.add_row(spec.experiment, spec.variant)
            check, size, mode, steps, _ = self.rows[name]
            check.setChecked(True)
            select(size, spec.size)
            select(mode, spec.backward)
            size.setEnabled(spec.reference is None)
            mode.setEnabled(spec.reference is None)
            steps.setValue(spec.steps)
            self.set_row_options(name, p)
            self.overrides[name] = {**p, "experiment": spec.experiment}
        adaptive = suite.get("adaptive_workers", False)
        self.explicit_workers = "workers" in suite
        self.adaptive.setChecked(adaptive)
        self.ram_target.setValue(suite.get("ram_target", self.catalog["default_ram_target"]))
        workers = suite.get(
            "workers", self.catalog["adaptive_workers" if adaptive else "default_workers"]
        )
        if self.workers.findData(workers) < 0:
            self.workers.addItem(str(workers), workers)
        select(self.workers, workers)
        self.continue_on_error.setChecked(not suite.get("fail_fast", False))
        if (baseline := suite.get("baseline")) and self.baseline.findData(baseline) < 0:
            self.baseline.addItem(baseline, baseline)
        self.baseline.setCurrentIndex(max(0, self.baseline.findData(suite.get("baseline"))))
        base = dict(profiles[0])
        base.pop("variant", None)
        base.pop("reference", None)
        for key in ("timeout", "profiler_program_support_count", "probe_relu", "probe_batchnorm"):
            if key in self.mixed:
                base.pop(key, None)
        for key in ("name", "description"):
            base.pop(key, None)
            if suite.get(key):
                base[key] = suite[key]
        return base

    def row_profile(self, name, base):
        # Preserve mixed settings until the corresponding shared field is edited.
        _, size, mode, steps, fidelity = self.rows[name]
        p = dict(self.overrides.get(name, base))
        p.update({k: v for k, v in base.items() if self.initial.get(k) != v})
        for key in (self.initial.keys() - base.keys()) | set(self.option_keys):
            p.pop(key, None)
        p.update(self.row_options[name])
        if base.get("frontend") == "crank":
            for key in ("tt_mode", *self.catalog["optimizations"]):
                if key == "optimization_level" and p.get("execution", "eager") != "eager":
                    continue
                p.pop(key, None)
            p["precision"] = "bfloat16"
        else:
            if base.get("backend") == "cpu" and base.get("execution") == "regional":
                p["execution"] = "regional"
            else:
                p.pop("execution", None)
            p.pop("frontend", None)
        if p.get("backend") != "ttsim":
            for key in ("stack", "noc", "device_timing", "tt_mode", *self.catalog["optimizations"]):
                p.pop(key, None)
        else:
            p["stack"] = base.get("stack", "reference")
            if any(base.get(k) != self.initial.get(k) for k in ("noc", "device_timing")):
                p.update(noc=base["noc"], device_timing=base["device_timing"])
            if base.get("frontend") != "crank" and fidelity.currentData() is not None:
                p["math_fidelity"] = fidelity.currentData()
        if not p.get("device_timing", p.get("noc")):
            p.pop("profiler_program_support_count", None)
        if p.get("const_eval") is False:
            p.pop("const_eval_cpu", None)
        if "reference" in p:
            p.pop("seed", None)
        else:
            p["size"] = size.currentData()
        experiment, _, variant = name.partition("--")
        if variant:
            p["variant"] = variant
        p.update(experiment=experiment, backward=mode.currentData(), steps=steps.value())
        return p

    def configuration(self, base, patches):
        from profiler.optimizations import SNAPSHOT_OPTIONS

        order = dict.fromkeys((*self.overrides, *self.rows)) if self.initial else self.rows
        profiles = [
            self.row_profile(name, base) for name in order if self.rows[name][0].isChecked()
        ]
        if not profiles:
            raise ValueError("Choose at least one model")
        # Hidden historical settings belong only to the original patch snapshot.
        if "patch_snapshot" not in patches:
            for profile in profiles:
                for key in SNAPSHOT_OPTIONS:
                    profile.pop(key, None)
        if len(profiles) == 1 and not (
            self.initial or patches or profiles[0].get("variant") or self.adaptive.isChecked()
        ):
            return profiles[0]
        result = {
            "version": 1,
            "profiles": profiles,
            "workers": self.workers.currentData(),
            "fail_fast": not self.continue_on_error.isChecked(),
            **patches,
        }
        if self.adaptive.isChecked():
            result.update(adaptive_workers=True, ram_target=self.ram_target.value())
        for k in ("name", "description"):
            if base.get(k):
                result[k] = base[k]
        if self.retry_of:
            result["retry_of"] = self.retry_of
        if self.baseline.currentData():
            result["baseline"] = self.baseline.currentData()
        return result
