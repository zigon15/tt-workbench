"""Shared palette and small vector icons for the native Qt widgets."""

from functools import lru_cache

from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QColor, QFont, QIcon, QPainter, QPalette, QPen, QPixmap, QPolygonF

# Graphite surfaces, shared by Qt stylesheets, rich text and custom painting.
BG = "#101010"
PANEL = "#181818"
CONTROL = "#222222"
HOVER = "#2c2c2c"
EDGE = "#333333"
SELECTED = "#383838"
BORDER = "#444444"
DIM = "#626262"
MUTED = "#999999"
SUB = "#bcbcbc"
TEXT = "#e5e5e5"
BRIGHT = "#ffffff"

# Data accents. Controls and panel backgrounds stay graphite.
TEAL = "#62d4b9"
PURPLE = "#bda1f2"
BLUE = "#7db7f9"
AMBER = "#efbd70"
NETWORKS = ("#6bcee3", PURPLE)
NOC_HEAT = ("#1cdfff", "#bb65ff")
SHARED = "#ff995c"
ERROR = "#e58f8f"
HEAT_PALETTES = {
    "Thermal": ("#0c1945", "#5534b8", "#c42a74", "#f4402e", "#ff9224", "#fff475"),
    "Inferno": ("#000004", "#420a68", "#932667", "#dd513a", "#fca50a", "#fcffa4"),
    "Viridis": ("#440154", "#414487", "#2a788e", "#22a884", "#7ad151", "#fde725"),
    "Monochrome": ("#141414", "#ffffff"),
}
ACTIVE_TENSIX = TEAL
TILES = {
    "DRAM": AMBER,
    "Ethernet": BLUE,
    "PCIe": "#ab93ec",
    "ARC": "#f092ae",
    "Router": BORDER,
    "Tensix": BORDER,
    "Harvested": EDGE,
}
STAGES = {
    "Model": BLUE,
    "Pass": PURPLE,
    "PyTorch": TEAL,
    "FX": TEAL,
    "AOTAutograd": TEAL,
    "CPU": TEAL,
    "TT-XLA": BLUE,
    "ATen": BLUE,
    "StableHLO": PURPLE,
    "TTIR": PURPLE,
    "TT-NN": PURPLE,
    "TT-Metal": NETWORKS[0],
    "Kernel": AMBER,
}


def palette():
    """Keep native controls and popups consistent with the painted surfaces."""
    result = QPalette()
    role = QPalette.ColorRole
    for key, color in {
        role.Window: PANEL,
        role.WindowText: TEXT,
        role.Base: BG,
        role.AlternateBase: CONTROL,
        role.Text: TEXT,
        role.PlaceholderText: MUTED,
        role.Button: CONTROL,
        role.ButtonText: TEXT,
        role.Highlight: SELECTED,
        role.HighlightedText: BRIGHT,
        role.Link: TEXT,
        role.LinkVisited: SUB,
        role.ToolTipBase: CONTROL,
        role.ToolTipText: TEXT,
        role.Accent: SUB,
    }.items():
        result.setColor(key, QColor(color))
    return result


def font(size=13, bold=False, mono=False):
    f = QFont()
    f.setFamilies(
        ["JetBrains Mono", "DejaVu Sans Mono", "Consolas"]
        if mono
        else ["Inter", "Ubuntu Sans", "Segoe UI", "Noto Sans"]
    )
    f.setPixelSize(size)
    f.setWeight(QFont.Weight.DemiBold if bold else QFont.Weight.Normal)
    f.setStyleStrategy(QFont.StyleStrategy.NoSubpixelAntialias)
    return f


def tint(color, alpha):
    c = QColor(color)
    c.setAlpha(alpha)
    return c


def phase_color(phase):
    return {"forward": TEAL, "backward": PURPLE}.get(phase, SUB)


@lru_cache(maxsize=512)
def tile_ink(shade, alpha):
    """Choose readable text using the luminance of the tile over the canvas."""

    def luminance(color):
        rgb = (channel / 255 for channel in color.getRgb()[:3])
        linear = (v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4 for v in rgb)
        return sum(c * w for c, w in zip(linear, (0.2126, 0.7152, 0.0722)))

    bg, fg = QColor(BG), QColor(shade)
    blend = QColor(
        *(round(b + (f - b) * alpha / 255) for b, f in zip(bg.getRgb()[:3], fg.getRgb()[:3]))
    )
    level = luminance(blend) + 0.05
    return BG if level / (luminance(bg) + 0.05) > 1.05 / level else BRIGHT


def icon(name, color=SUB):
    pix = QPixmap(48, 48)
    pix.fill(Qt.GlobalColor.transparent)
    pix.setDevicePixelRatio(2)
    p = QPainter(pix)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    pen = QPen(QColor(color), 1.8)
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
    p.setPen(pen)
    shapes = {
        "folder": [[(2, 18), (2, 5), (10, 5), (12, 8), (21, 8), (21, 18), (2, 18)]],
        "next": [[(7, 5), (14, 12), (7, 19)], [(18, 5), (18, 19)]],
        "prev": [[(17, 5), (10, 12), (17, 19)], [(6, 5), (6, 19)]],
        "refresh": [[(20, 4), (20, 10), (14, 10)]],
        "search": [[(15, 15), (20, 20)]],
        "fit": [
            [(4, 9), (4, 4), (9, 4)],
            [(15, 4), (20, 4), (20, 9)],
            [(4, 15), (4, 20), (9, 20)],
            [(15, 20), (20, 20), (20, 15)],
        ],
        "plus": [[(6, 12), (18, 12)], [(12, 6), (12, 18)]],
        "minus": [[(6, 12), (18, 12)]],
        "stages": [[(3, 6), (21, 6)], [(6, 12), (18, 12)], [(9, 18), (15, 18)]],
    }
    for points in shapes.get(name, []):
        p.drawPolyline(QPolygonF([QPointF(x, y) for x, y in points]))
    if name == "refresh":
        p.drawArc(4, 4, 16, 16, 32 * 16, 303 * 16)
    if name == "search":
        p.drawEllipse(4, 4, 13, 13)
    if name == "dot":
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(color))
        p.drawEllipse(4, 4, 16, 16)
    if name == "settings":
        p.translate(12, 12)
        p.drawEllipse(QPointF(), 3, 3)
        p.drawEllipse(QPointF(), 7, 7)
        for _ in range(8):
            p.drawLine(0, 7, 0, 10)
            p.rotate(45)
    if name in ("operations", "inspector", "timeline"):
        p.drawRoundedRect(2, 4, 20, 16, 2, 2)
        x, y, width, height = {
            "operations": (5, 7, 4, 10),
            "inspector": (15, 7, 4, 10),
            "timeline": (5, 13, 14, 4),
        }[name]
        p.fillRect(x, y, width, height, QColor(color))
    if name == "logo":
        p.setPen(Qt.PenStyle.NoPen)
        for y, shade in [(11, DIM), (7, MUTED), (3, TEXT)]:
            p.setBrush(QColor(shade))
            p.drawPolygon(
                QPolygonF(
                    [QPointF(1, y + 5), QPointF(12, y), QPointF(23, y + 5), QPointF(12, y + 10)]
                )
            )
    p.end()
    return QIcon(pix)


STYLE = f"""
QWidget {{ color:{TEXT}; background:{PANEL}; }}
QMainWindow, #base, QSplitter::handle {{ background:{EDGE}; }}
QSplitter::handle:hover {{ background:{DIM}; }}
QLabel {{ background:transparent; }}
QLabel#brand {{ font-size:18px; font-weight:650; }}
QLabel#heading {{ font-size:15px; font-weight:600; }}
QLabel#metric {{ font-weight:600; }}
#timelineSummary QLabel#rate {{ color:{TEAL}; font-weight:600; }}
QLabel#caption {{ font-size:11px; font-weight:600; letter-spacing:1px; color:{MUTED}; }}
QLabel#sub {{ color:{SUB}; }}
QLabel#tag {{ color:{TEXT}; background:{CONTROL}; border-radius:4px; padding:4px 9px; font-weight:600; }}
QLabel#status {{ color:{MUTED}; padding:5px 14px; background:{BG}; }}
QPushButton, QComboBox, QLineEdit, QToolButton {{
    border:1px solid {BORDER}; border-radius:5px; background:{CONTROL}; padding:4px 8px;
    selection-background-color:{SELECTED}; selection-color:{BRIGHT}; min-height:19px;
}}
QComboBox {{ padding-right:22px; }}
QComboBox::drop-down {{ width:20px; border:0; }}
QComboBox QAbstractItemView {{ background:{CONTROL}; border:1px solid {BORDER};
    selection-background-color:{SELECTED}; selection-color:{BRIGHT}; outline:0; padding:4px; }}
QComboBox QAbstractItemView::item {{ padding:5px; }}
QToolButton {{ padding:3px; }}
QToolButton#help {{
    padding:0; border-radius:10px; color:{SUB}; font-weight:600;
}}
QToolButton#stages::menu-indicator, QToolButton#settings::menu-indicator {{ image:none; }}
QMenu {{ background:{CONTROL}; border:1px solid {BORDER}; }}
QMenu::item:selected {{ background:{SELECTED}; }}
QPushButton:hover, QToolButton:hover, QComboBox:hover {{ background:{HOVER}; border-color:{DIM}; }}
QPushButton:checked, QToolButton:checked {{ background:{SELECTED}; color:{BRIGHT}; border-color:{SUB}; }}
QPushButton:disabled, QToolButton:disabled, QComboBox:disabled {{ background:{PANEL}; color:{MUTED}; border-color:{EDGE}; }}
QLineEdit {{ background:{BG}; border-color:{EDGE}; }}
QLineEdit:focus, QComboBox:focus, QPushButton:focus, QToolButton:focus {{ border-color:{MUTED}; }}
QPushButton#runStatus {{ border-radius:4px; font-weight:600; }}
QPushButton#steps {{ border-top-right-radius:0; border-bottom-right-radius:0; }}
QPushButton#cycles {{ border-top-left-radius:0; border-bottom-left-radius:0; }}
QTabWidget::pane {{ border:0; border-top:1px solid {EDGE}; background:{PANEL}; }}
QTabBar::tab {{ color:{SUB}; font-weight:550; padding:9px 11px; border-bottom:2px solid transparent; }}
#inspectorTabs QTabBar::tab {{ padding:9px 6px; font-size:12px; }}
QTabBar::tab:hover {{ background:{CONTROL}; }}
QTabBar::tab:selected {{ color:{BRIGHT}; border-color:{TEXT}; }}
QTabBar::tab:disabled {{ color:{DIM}; background:transparent; }}
QTabBar {{ qproperty-drawBase:false; }}
QListWidget, QGraphicsView, QTextBrowser, QPlainTextEdit, QTableWidget, QTreeWidget {{
    outline:none; border:none; selection-background-color:{SELECTED}; selection-color:{BRIGHT}; }}
QTreeWidget::item {{ padding:4px 6px; }}
QTreeWidget {{ background:{BG}; alternate-background-color:{PANEL}; }}
QTreeWidget::item:hover {{ background:{HOVER}; }}
QPlainTextEdit {{ background:{BG}; color:{TEXT}; padding:10px; }}
QHeaderView::section {{ background:{CONTROL}; color:{SUB}; border:0; padding:6px; }}
QTableWidget {{ gridline-color:{EDGE}; }}
QSlider::groove:horizontal {{ height:4px; border-radius:2px; background:{BORDER}; }}
QSlider::sub-page:horizontal {{ background:{SUB}; border-radius:2px; }}
QSlider::handle:horizontal {{ background:{TEXT}; width:12px; margin:-4px 0; border-radius:6px; }}
QSlider::handle:horizontal:hover {{ background:{BRIGHT}; }}
QSlider::handle:horizontal:disabled {{ background:{DIM}; }}
QScrollBar:vertical {{ background:transparent; width:9px; }}
QScrollBar:horizontal {{ background:transparent; height:9px; }}
QScrollBar::handle {{ background:{BORDER}; border-radius:4px; min-height:22px; min-width:22px; }}
QScrollBar::handle:hover {{ background:{DIM}; }}
QScrollBar::add-line, QScrollBar::sub-line {{ width:0px; height:0px; }}
QScrollBar::add-page, QScrollBar::sub-page {{ background:transparent; }}
QToolTip {{ background:{CONTROL}; color:{TEXT}; padding:4px; border:1px solid {DIM}; }}
"""
