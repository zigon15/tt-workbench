"""Path view for the trace workspace."""

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QMenu,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from tt_explorer.analysis.path_data import COMPILER_STAGES, MODES
from tt_explorer.ui.controls import box, button, combo
from tt_explorer.ui.help import (
    PATH_SCOPES,
    PATH_VIEWS,
    STAGE_HELP,
    explain_options,
)
from tt_explorer.views.op_path import OperationPath


class PathView(QWidget):
    activated = Signal(object, object, bool)

    def __init__(self, selection, config):
        super().__init__()
        self.selection = selection
        self.config = config
        layout = QVBoxLayout(self)
        layout.setSpacing(0)
        layout.setContentsMargins(0, 0, 0, 0)
        self.pipeline = OperationPath()
        self.pipeline.activated.connect(self.select_branch)
        bar, row = box(margin=6, spacing=4)
        self.path_mode = combo("Op path view")
        for key, name in MODES.items():
            self.path_mode.addItem(name, key)
        explain_options(self.path_mode, PATH_VIEWS)
        mode = self.config.get("mode", "layered")
        self.path_mode.setCurrentIndex(max(0, self.path_mode.findData(mode)))
        self.path_mode.currentIndexChanged.connect(self.draw_path)
        row.addWidget(self.path_mode, 3)
        self.scope = combo("Scope")
        for name, key in (("Model", "model"), ("Layer", "layer"), ("Operation", "operation")):
            self.scope.addItem(name, key)
        explain_options(self.scope, PATH_SCOPES)
        self.scope.setCurrentIndex(max(0, self.scope.findData(self.config.get("scope", "model"))))
        self.scope.currentIndexChanged.connect(self.draw_path)
        row.addWidget(self.scope, 2)
        stages = button("stages", "Visible stages")
        menu = self.stages_menu = QMenu(stages)
        menu.setToolTipsVisible(True)
        self.pipeline.hidden_stages = set(self.config.get("hidden", []))
        for name in (*COMPILER_STAGES, "Kernels"):
            action = menu.addAction(name)
            action.setToolTip(STAGE_HELP[name])
            action.setCheckable(True)
            action.setChecked(name not in self.pipeline.hidden_stages)
            action.toggled.connect(
                lambda visible, name=name: self.pipeline.set_stage(name, visible)
            )
        stages.setMenu(menu)
        stages.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        row.addWidget(stages)
        row.addWidget(button("minus", "Zoom out", lambda: self.pipeline.zoom(0.8)))
        row.addWidget(
            button(
                "fit",
                "Fit path · Drag to pan · Ctrl+wheel to zoom",
                lambda: self.pipeline.fit(full=True),
            )
        )
        row.addWidget(button("plus", "Zoom in", lambda: self.pipeline.zoom(1.25)))
        layout.addWidget(bar)
        layout.addWidget(self.pipeline)

    def save_controls(self):
        self.config.update(
            mode=self.path_mode.currentData(),
            scope=self.scope.currentData(),
            hidden=sorted(self.pipeline.hidden_stages),
        )

    def display(self, new_run, changed):
        if self.selection.row < 0:
            self.pipeline.clear(
                "No matching operations" if self.selection.run else "No run selected"
            )
        else:
            self.draw_path()

    def draw_path(self):
        for action in self.stages_menu.actions():
            action.setEnabled(
                action.text() == "Kernels" or self.path_mode.currentData() != "timeline"
            )
        row = self.selection.row
        if 0 <= row < len(self.selection.indices):
            self.pipeline.display(
                self.selection.run,
                self.selection.indices,
                self.selection.indices[row],
                self.scope.currentData(),
                self.path_mode.currentData(),
            )

    def select_branch(self, index, stage, inspect):
        if index not in self.selection.indices:
            return
        self.selection.seek.emit(self.selection.indices.index(index))
        self.activated.emit(self, stage.documents, inspect)
