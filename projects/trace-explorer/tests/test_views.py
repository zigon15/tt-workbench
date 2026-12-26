"""Pages can display selections without constructing a main window."""

import pytest
from PySide6.QtWidgets import QApplication

from tt_explorer.analysis.data import Run
from tt_explorer.chip.pane import ChipPane
from tt_explorer.selection import Selection
from tt_explorer.views.checks import ChecksView
from tt_explorer.views.graph_view import GraphView
from tt_explorer.views.path_view import PathView
from tt_explorer.views.source import SourceView


@pytest.mark.parametrize("page", [ChecksView, ChipPane, GraphView, PathView, SourceView])
def test_empty_page(page):
    app = QApplication.instance() or QApplication(["test", "-platform", "offscreen"])
    selection = Selection()
    component = page(selection, {})
    component.display(True, True)
    component.show()
    app.processEvents()
    assert component.isVisible()
    component.close()


def test_checks_show_reference_precision_for_new_and_legacy_runs(app, trace):
    selection = Selection()
    selection.run = Run(trace)
    selection.run.meta["precision"] = "bfloat16"
    view = ChecksView(selection, {})
    view.display(True, True)
    assert "CPU reference (FP32)" in view.check_title.text()
    selection.run.meta["reference_precision"] = "bfloat16"
    view.display(True, True)
    assert "CPU reference (BF16)" in view.check_title.text()
    view.close()
