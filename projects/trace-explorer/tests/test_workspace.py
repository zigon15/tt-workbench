import json
from itertools import pairwise

from PySide6.QtCore import QEvent, QPoint, QSettings, QSize, Qt
from PySide6.QtGui import QHelpEvent, QImage
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QComboBox, QLabel, QToolButton, QToolTip

from tt_explorer import command as cli
from tt_explorer.window import Viewer
from tt_topology import Link


def test_pane_switching_and_persistence(trace, app, tmp_path):
    settings = QSettings(str(tmp_path / "panes.ini"), QSettings.Format.IniFormat)
    w = Viewer(trace.parents[1], trace, settings=settings)
    w.resize(960, 960)
    w.show()
    app.processEvents()
    w.layout_picker.setCurrentIndex(w.layout_picker.findData("columns"))
    app.processEvents()
    assert w.tabs.views == ["path", "chip"]
    assert w.tabs.visible("path")[0].pipeline.isVisible() and w.active_chip.chip_map.isVisible()
    w.active_chip.chip_map.zoom_at(2)
    select = w.tabs.panes[0].selector
    select.setCurrentIndex(select.findData("chip"))
    assert w.tabs.views == ["chip", "chip"]
    left, right = w.tabs.visible("chip")
    assert left.chip_map.zoom == 1 and right.chip_map.zoom == 2
    left.map_controls.heat_mode.setCurrentIndex(left.map_controls.heat_mode.findData("dual"))
    assert left.chip_map.heat_mode == "dual" and right.chip_map.heat_mode == "combined"
    left.network.setCurrentIndex(1)
    right.network.setCurrentIndex(2)
    opts = left.map_controls
    opts.arrow.setCurrentIndex(opts.arrow.findData("byte_hops"))
    opts.heat.setCurrentIndex(opts.heat.findData("dram_bytes"))
    opts.show_arrows.setChecked(False)
    opts.depth.setCurrentIndex(opts.depth.findData(0))
    opts.direction.setCurrentIndex(opts.direction.findData("incoming"))
    opts.delay.setValue(3.5)
    opts.tooltips.setChecked(True)
    left.navigation.mode.setCurrentIndex(left.navigation.mode.findData("time"))
    left.navigation.window_ticks.setValue(25)
    left.navigation.speed.setCurrentIndex(left.navigation.speed.findData(2.0))
    navigation = left.navigation.settings()
    saved = opts.settings()
    assert left.chip_map.heat_max == 32 and right.chip_map.heat_key == "pressure_pct"
    assert not left.chip_map.show_arrows and right.chip_map.show_arrows
    assert [c.noc for c in left.commands] == [0]
    assert [c.noc for c in right.commands] == [1]
    w.tabs.rows[0].moveSplitter(380, 1)
    original = w.tabs.rows[0].sizes()
    w.tabs.arrange("rows")
    select.setCurrentIndex(select.findData("source"))
    assert w.tabs.views == ["source", "chip"]
    w.tabs.arrange("columns")
    app.processEvents()
    assert w.tabs.views == ["chip", "chip"]
    w.close()
    settings.sync()
    restored = Viewer(trace.parents[1], trace, settings=settings)
    restored.resize(960, 960)
    restored.show()
    app.processEvents()
    try:
        assert restored.tabs.views == ["chip", "chip"]
        left, right = restored.tabs.visible("chip")
        assert left.chip_map.zoom == 1 and right.chip_map.zoom == 2
        assert left.network.currentData() == 0 and right.network.currentData() == 1
        assert left.map_controls.settings() == saved
        assert left.navigation.settings() == navigation
        assert right.navigation.mode.currentData() == "transfer"
        assert not right.chip_map.tooltips and right.chip_map.max_depth == 1
        assert left.chip_map.heat_mode == "combined"
        left.network.setCurrentIndex(0)
        assert left.chip_map.heat_mode == "dual" and right.chip_map.heat_mode == "combined"
        assert restored.tabs.rows[0].sizes() == original
        restored.tabs.arrange("rows")
        assert restored.tabs.views == ["source", "chip"]
        manifest = trace / "manifest.json"
        original = manifest.read_text()
        manifest.write_text(json.dumps(dict(json.loads(original), backend="cpu")))
        restored.refresh(trace)
        assert "chip" not in restored.tabs.views
        manifest.write_text(original)
        restored.refresh(trace)
        assert restored.tabs.views == ["source", "chip"]
        restored.search.setText("nothing matches")
        assert not restored.indices and not restored.tabs.visible("source")[0].code.toPlainText()
    finally:
        restored.close()


def test_restore_chip_without_direction_filter(trace, app, tmp_path):
    file = next((trace / "traces/noc").glob("noc_trace*.json"))
    rows = json.loads(file.read_text())
    # A write and the existing read return payload along the same physical route.
    rows.insert(1, dict(rows[1], noc="NOC_0", sx=0, sy=0, dx=1, dy=1, num_bytes=64))
    file.write_text(json.dumps(rows))
    settings = QSettings(str(tmp_path / "old.ini"), QSettings.Format.IniFormat)
    settings.setValue("workspace", {"layout": "single"})
    settings.setValue(
        "pane0", {"map": 0, "direction": 2, "link": [0, 0, 0, 1, 0], "chip_run": str(trace)}
    )
    w = Viewer(trace.parents[1], trace, view="chip", settings=settings)
    try:
        pane = w.active_chip
        assert pane.chip_map.selected_link == Link(0, (0, 0), (1, 0))
        assert pane.link_history[0] == 96
        assert len(pane.commands) == 2 and "Read/write" in pane.flow.text()
        pane.pick_core(None)
        assert len(pane.commands) == 3 and {t.read for t in pane.commands} == {True, False}
        assert "Transfer direction" not in {
            field.accessibleName() for field in pane.findChildren(QComboBox)
        }
    finally:
        w.close()
    assert "direction" not in settings.value("pane0")


def test_duplicate_panes_and_context_help(viewer, app):
    w = viewer
    w.tabs.arrange("columns")
    left = w.tabs.visible("path")[0]
    selector = w.tabs.panes[1].selector
    # Choosing the same view a second time must leave the original pane alone.
    left.path_mode.setCurrentIndex(left.path_mode.findData("flame"))
    left.pipeline.zoom(1.25)
    scale = left.pipeline.transform().m11()
    selector.setCurrentIndex(selector.findData("path"))
    right = w.tabs.visible("path")[1]
    right.path_mode.setCurrentIndex(right.path_mode.findData("timeline"))
    app.processEvents()
    assert left.pipeline.mode == "flame" and right.pipeline.mode == "timeline"
    assert left.pipeline.transform().m11() == scale
    w.next.click()
    assert left.pipeline.current == right.pipeline.current == 1
    assert left.pipeline.transform().m11() == scale

    def help_text(parent, name):
        button = next(
            b
            for b in parent.findChildren(QToolButton, "help")
            if b.isVisible() and b.accessibleName() == f"{name} help"
        )
        QTest.mouseClick(button, Qt.MouseButton.LeftButton)
        app.processEvents()
        popup = app.activePopupWidget()
        assert popup
        text = popup.findChild(QLabel).text()
        popup.close()
        return text

    def check_options(field):
        role = Qt.ItemDataRole.ToolTipRole
        tips = [field.itemData(i, role) for i in range(field.count())]
        assert len(set(tips)) == field.count()
        assert all(field.itemText(i) in tip and "<br>" in tip for i, tip in enumerate(tips))
        assert field.toolTip() == tips[field.currentIndex()]

    def hover_option(field, index):
        selected = field.currentIndex()
        field.showPopup()
        app.processEvents()
        view = field.view()
        viewport = view.viewport()
        pos = view.visualRect(view.model().index(index, 0)).center()
        event = QHelpEvent(QEvent.Type.ToolTip, pos, viewport.mapToGlobal(pos))
        app.sendEvent(viewport, event)
        text = QToolTip.text()
        QToolTip.hideText()
        field.hidePopup()
        assert field.currentIndex() == selected
        return text

    assert not left.findChildren(QToolButton, "help")
    check_options(left.path_mode)
    check_options(right.path_mode)
    check_options(left.scope)
    assert "Flame graph" in left.path_mode.toolTip()
    assert "Execution timeline" in right.path_mode.toolTip()
    assert "compiler stages" in hover_option(left.path_mode, 0)
    assert "same step and pass" in hover_option(left.scope, 1)
    assert left.stages_menu.toolTipsVisible()
    assert all(a.toolTip() != a.text() for a in left.stages_menu.actions())
    assert "multiple metrics" in help_text(w, "Timeline")
    assert "NoC 0" in help_text(w.history_panel.chart_scroll, "Timeline")
    w.history_panel.series.setCurrentIndex(w.history_panel.series.findData("logical"))
    assert "Padded size" in help_text(w, "Timeline")

    w.prev.click()
    w.tabs.choose(0, "chip")
    left = w.tabs.visible("chip")[0]
    left.pick_core((0, 0), source=True)
    left.chip_map.zoom_at(2)
    w.tabs.choose(1, "chip")
    right = w.tabs.visible("chip")[1]
    assert left.chip_map.selected == (0, 0) and left.chip_map.zoom == 2
    assert right.chip_map.selected is None and right.chip_map.zoom == 1
    right.map_mode.setCurrentIndex(right.map_mode.findData("shared"))
    controls = left.map_controls
    for field in (left.map_mode, left.network, controls.arrow, controls.heat, controls.heat_mode):
        check_options(field)
    assert [left.map_mode.itemText(i) for i in range(3)] == [
        "Physical routes",
        "Shared routes",
        "Direct connections",
    ]
    assert "Physical routes" in left.map_mode.toolTip()
    assert "multiple flows" in right.map_mode.toolTip()
    assert "skipping intermediate routers" in hover_option(left.map_mode, 2)
    assert "distinct route hops" in hover_option(controls.arrow, 1)
    assert "DRAM tile" in hover_option(controls.heat, 2)
    assert [b.accessibleName() for b in left.findChildren(QToolButton, "help")] == ["Chip help"]
    chip = help_text(left, "Chip")
    assert "Tensix" in chip and "DRAM" in chip and "click an arrow" in chip
    assert left.chip_map.selected == (0, 0)


def test_independent_source_and_graph_choices(trace, app, tmp_path):
    (trace / "graphs/fx.json").write_text('{"nodes":[]}')
    settings = QSettings(str(tmp_path / "views.ini"), QSettings.Format.IniFormat)
    w = Viewer(trace.parents[1], trace, view="path", settings=settings)
    w.show()
    w.tabs.arrange("columns")
    left = w.tabs.visible("path")[0]
    left.path_mode.setCurrentIndex(left.path_mode.findData("flame"))
    w.tabs.choose(1, "path")
    right = w.tabs.visible("path")[1]
    right.scope.setCurrentIndex(right.scope.findData("layer"))
    right.path_mode.setCurrentIndex(right.path_mode.findData("timeline"))
    w.tabs.choose(0, "graph")
    w.tabs.choose(1, "graph")
    left, right = w.tabs.visible("graph")
    right.files.setCurrentIndex(1)
    assert left.files.currentData() != right.files.currentData()
    w.tabs.choose(0, "source")
    w.tabs.choose(1, "source")
    left, right = w.tabs.visible("source")
    right.doc_choice.setCurrentIndex(1)
    assert left.filename.text() != right.filename.text()
    w.close()
    settings.sync()
    restored = Viewer(trace.parents[1], trace, settings=settings)
    restored.show()
    app.processEvents()
    try:
        a, b = restored.tabs.visible("source")
        assert a.filename.text() == left.filename.text()
        assert b.filename.text() == right.filename.text()
        for slot in (0, 1):
            restored.tabs.choose(slot, "graph")
        a, b = restored.tabs.visible("graph")
        assert a.files.currentIndex() == 0 and b.files.currentIndex() == 1
        for slot in (0, 1):
            restored.tabs.choose(slot, "path")
        a, b = restored.tabs.visible("path")
        assert a.pipeline.mode == "flame" and b.pipeline.mode == "timeline"
        assert a.pipeline.scope == "model" and b.pipeline.scope == "layer"
    finally:
        restored.close()


def test_header_wraps_without_resetting_filters(viewer, app):
    w = viewer
    w.step.setCurrentIndex(1)
    w.phase.setCurrentIndex(1)
    w.layer.setCurrentIndex(1)
    w.search.setText("Matmul")
    fields = [w.step, w.phase, w.layer, w.search]
    for width in (1920, 960, 520, 960, 1510):
        w.resize(width, 900)
        app.processEvents()
        assert w.check_button.isVisible() == w.badge.isVisible() == (width >= 760)
        if w.badge.isVisible():
            assert w.check_button.parentWidget() is w.run_controls
            gap = w.check_button.x() - w.badge.x() - w.badge.width()
            assert gap == w.run_controls.layout().spacing()
            assert w.check_button.y() == w.badge.y()
        positions = [control.mapTo(w, QPoint()) for control in (w.prev, w.next, *fields)]
        first = w.runs_button.mapTo(w, QPoint()).y()
        assert len({p.y() for p in positions[2:]}) == 1
        assert positions[0].y() == positions[1].y()
        if width >= 1510:
            assert all(p.y() == first for p in positions)
        else:
            assert positions[-1].y() > first
        assert len({first, *(p.y() for p in positions)}) <= 2
        assert all(a.x() + a.width() <= b.x() for a, b in pairwise(fields))
        assert positions[-1].x() + w.search.width() <= width
        assert w.indices == [0] and w.search.text() == "Matmul"
        assert all(f.currentIndex() == 1 for f in fields[:3])


def test_half_screen_and_panel_shortcuts(trace, app):
    w = Viewer(trace.parents[1], trace)
    w.resize(960, 1000)
    w.show()
    app.processEvents()
    try:
        assert w.width() == 960
        assert w.windowHandle().minimumWidth() <= 960
        assert all(w.body.sizes()) and w.history_panel.timeline.isVisible()
        assert w.filters.y() == w.navigation.y()
        initial = w.body.sizes()
        for key, panel in (
            (Qt.Key.Key_1, w.operations_panel),
            (Qt.Key.Key_2, w.inspector),
            (Qt.Key.Key_3, w.history_panel),
        ):
            QTest.keyClick(w, key, Qt.KeyboardModifier.ControlModifier)
            assert panel.isHidden()
        assert w.tabs.width() > initial[1]
        w.resize(1400, 900)
        app.processEvents()
        assert all(w.body.sizes()) and w.history_panel.timeline.isVisible()
        w.resize(960, 1000)
        app.processEvents()
        assert not w.operations_panel.ops.isVisible() and not w.inspector.isVisible()
        assert not w.history_panel.timeline.isVisible()
    finally:
        w.close()


def test_wide_header_keeps_title_next_to_logo(trace, app):
    w = Viewer(trace.parents[1], trace)
    w.resize(3200, 900)
    w.show()
    app.processEvents()
    try:
        assert w.brand.isVisible()
        gap = w.brand.x() - w.logo.x() - w.logo.pixmap().deviceIndependentSize().width()
        assert gap == w.run_controls.layout().spacing()
    finally:
        w.close()


def test_narrow_viewer(trace, app):
    w = Viewer(trace.parents[1], trace)
    w.resize(780, 850)
    w.show()
    app.processEvents()
    try:
        assert w.filters.y() > w.run_controls.y()
        assert w.operations_panel.ops.isVisible() and not w.inspector.isVisible()
        w.panel_buttons["inspector"].click()
        assert (
            not w.operations_panel.ops.isVisible()
            and w.inspector.isVisible()
            and w.tabs.isVisible()
        )
        w.resize(520, 560)
        app.processEvents()
        assert w.size() == QSize(520, 560)
        assert w.tabs.isVisible() and not w.history_panel.timeline.isVisible()
        assert w.active_chip.chip_map.geometry().bottom() < w.active_chip.flow.y()
        w.panel_buttons["operations"].click()
        assert w.operations_panel.ops.isVisible() and w.tabs.isHidden()
        QTest.keyClick(w, Qt.Key.Key_Escape)
        assert w.tabs.isVisible() and not w.operations_panel.ops.isVisible()
    finally:
        w.close()


def test_layout_restored(trace, app, tmp_path):
    settings = QSettings(str(tmp_path / "viewer.ini"), QSettings.Format.IniFormat)
    w = Viewer(trace.parents[1], trace, settings=settings)
    w.resize(760, 750)
    w.show()
    app.processEvents()
    w.body.moveSplitter(230, 1)
    w.vertical.moveSplitter(400, 1)
    initial = w.history_panel.timeline_summary.width()
    w.history_panel.moveSplitter(435, 1)
    app.processEvents()
    assert w.history_panel.timeline_summary.width() > initial
    assert (
        w.history_panel.cycles_button.mapTo(w.history_panel, QPoint()).x()
        + w.history_panel.cycles_button.width()
        < 435
    )
    sizes = w.body.sizes(), w.vertical.sizes(), w.history_panel.sizes()
    # Qt clamps restored geometry to the available screen on high-DPI desktops.
    w.resize(w.minimumSize())
    w.close()
    restored = Viewer(trace.parents[1], trace, settings=settings)
    restored.show()
    app.processEvents()
    try:
        assert restored.size() == w.minimumSize()
        restored.resize(760, 750)
        app.processEvents()
        assert (
            restored.body.sizes(),
            restored.vertical.sizes(),
            restored.history_panel.sizes(),
        ) == sizes
    finally:
        restored.close()


def test_viewer_snapshot(app, trace, tmp_path):
    image = tmp_path / "chip.png"
    assert cli.main([str(trace), "--view", "chip", "--screenshot", str(image)]) == 0
    assert QImage(str(image)).size() == QSize(1460, 954) * app.primaryScreen().devicePixelRatio()
