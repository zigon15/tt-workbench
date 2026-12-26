"""Pages can display selections without constructing a main window."""

import pytest
from PySide6.QtWidgets import QApplication

from tt_explorer.checks_view import ChecksView
from tt_explorer.chip_pane import ChipPane
from tt_explorer.graph_view import GraphView
from tt_explorer.path_view import PathView
from tt_explorer.selection import Selection
from tt_explorer.source_view import SourceView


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
