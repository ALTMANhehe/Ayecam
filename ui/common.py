"""Small widgets, helpers and styles shared by the UI files."""

from PyQt6.QtWidgets import (
    QHBoxLayout, QFrame, QSizePolicy,
)
from PyQt6.QtGui import (
    QPixmap, QPainter, QColor,
)
from PyQt6.QtCore import Qt
from PyQt6 import sip





def _widget_alive(widget) -> bool:
    """A deleted Qt wrapper still compares non-None, so ask sip directly."""
    if widget is None:
        return False
    try:
        return not sip.isdeleted(widget)
    except Exception:
        return False


def _tint_pixmap(pix: QPixmap, color_hex: str, size: int = 20) -> QPixmap:
    """Scale pixmap cleanly and tint non-transparent pixels to color_hex."""
    scaled = pix.scaled(
        size, size,
        Qt.AspectRatioMode.KeepAspectRatio,
        Qt.TransformationMode.SmoothTransformation,
    )
    tinted = QPixmap(scaled.size())
    tinted.fill(Qt.GlobalColor.transparent)

    painter = QPainter(tinted)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
    painter.drawPixmap(0, 0, scaled)
    painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceIn)
    painter.fillRect(tinted.rect(), QColor(color_hex))
    painter.end()
    return tinted


PANEL_QSS = """
QTabWidget::pane { border: none; border-top: 1px solid #302E31; }
QTabBar#panelTabs::tab {
    background: transparent; color: #838283; border: none; border-radius: 0;
    border-bottom: 2px solid transparent; padding: 5px 6px; margin: 0;
    min-width: 0; min-height: 16px; max-height: 18px; font-size: 11px;
}
QTabBar#panelTabs::tab:hover { color: #D6D5D6; }
QTabBar#panelTabs::tab:selected {
    color: #FFFFFF; background: transparent; border: none;
    border-bottom: 2px solid #D6D5D6;
}
QPushButton { padding: 5px 10px; min-height: 16px; }
QFrame#seg { background: #0A090A; border: 1px solid #302E31; border-radius: 6px; }
QFrame#seg QPushButton { background: transparent; border: none; border-radius: 4px; color: #838283; padding: 3px 8px; min-width: 44px; }
QFrame#seg QPushButton:hover { color: #D6D5D6; }
QFrame#seg QPushButton:checked, QFrame#seg QPushButton:checked:disabled { background: #D6D5D6; color: #0A090A; }
QFrame#gside, QStackedWidget#gviews { background: transparent; border: none; }
QLabel#gtitle { font-size: 13px; font-weight: bold; }
QFrame#seg[wide="true"] { border: none; border-radius: 15px; }
QFrame#seg[wide="true"] QPushButton { border-radius: 13px; padding: 0; min-width: 0; min-height: 26px; }
QFrame#gcard QLabel { font-size: 12px; font-weight: bold; }
QFrame#gcard QComboBox { border: none; border-radius: 13px; background: #131214; padding: 0 12px; min-height: 26px; }
QSplitter { background: transparent; border: none; }
QTabWidget QScrollArea, QScrollArea > QWidget#qt_scrollarea_viewport { background: transparent; border: none; }
QTabWidget QStackedWidget { background: transparent; border: none; }
QSplitter::handle { background: transparent; border-radius: 3px; }
QSplitter::handle:hover, QSplitter::handle:pressed { background: #59585A; }
QToolTip {
    background: #262527; color: #D6D5D6; border: 1px solid #59585A;
    padding: 0 3px; font-size: 9px;
}
"""


class SegSwitch(QFrame):
    """A small row of buttons where the lit box shows the current choice."""

    def __init__(self, buttons):
        super().__init__()
        self.setObjectName("seg")
        self.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
        row = QHBoxLayout(self)
        row.setContentsMargins(2, 2, 2, 2)
        row.setSpacing(2)
        for b in buttons:
            b.setCheckable(True)
            row.addWidget(b)

    def make_wide(self):
        """Full-width pill: the choices share the space from end to end."""
        self.setProperty("wide", True)
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
        self.setFixedHeight(30)
        for i in range(self.layout().count()):
            btn = self.layout().itemAt(i).widget()
            btn.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
            btn.setFixedHeight(26)
            self.layout().setStretch(i, 1)
