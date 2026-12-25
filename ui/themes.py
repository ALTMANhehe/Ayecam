"""Theme definitions and helpers for the Ayecam Qt UI.

Modernised dark themes: refined colour palettes, consistent spacing,
rounded cards, subtle hover/pressed states and focus rings. Nothing here
touches business logic — it is pure presentation.
"""

import re

from PyQt6.QtGui import QColor

# ---------------------------------------------------------------------------
# shared palette helpers
# ---------------------------------------------------------------------------

NOCTALIA_QSS = """
QMainWindow { background: #161b22; color: #c9d1d9; }
QWidget { background: #161b22; color: #c9d1d9; }
QLabel { color: #c9d1d9; }

/* ---- buttons ---- */
QPushButton {
    background: #21262d;
    color: #c9d1d9;
    border: 1px solid #30363d;
    border-radius: 8px;
    padding: 6px 14px;
    min-height: 28px;
    font-size: 12px;
}
QPushButton:hover { background: #30363d; border-color: #515966; }
QPushButton:pressed { background: #0d1117; border-color: #515966; }
QPushButton:disabled { background: #161b22; color: #6e7681; border-color: #30363d; }
QPushButton:checked { background: #238636; color: #ffffff; border: 1px solid #2ea043; }

/* ---- tabs ---- */
QTabWidget { border: none; }
QTabWidget::pane { border: none; top: 0px; }
QTabBar { background: transparent; border: none; }
QTabBar::tab {
    background: #21262d;
    color: #8b949e;
    min-width: 72px;
    min-height: 34px;
    padding: 4px 14px;
    margin-right: 6px;
    border: 1px solid #30363d;
    border-bottom: none;
    border-top-left-radius: 10px;
    border-top-right-radius: 10px;
    font-size: 12px;
}
QTabBar::tab:hover { background: #30363d; color: #c9d1d9; border-color: #515966; }
QTabBar::tab:selected {
    background: #161b22;
    color: #58a6ff;
    border: 1px solid #515966;
    border-bottom: 2px solid #161b22;
    margin-bottom: -1px;
}

/* ---- inputs ---- */
QLineEdit, QTextEdit, QComboBox, QSpinBox, QDoubleSpinBox, QTableWidget {
    background: #0d1117;
    color: #c9d1d9;
    border: 1px solid #30363d;
    border-radius: 6px;
    padding: 4px 8px;
    min-height: 26px;
}
QLineEdit:focus, QTextEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus {
    border-color: #58a6ff;
}
QComboBox::drop-down { border: none; width: 24px; }
QComboBox::down-arrow { image: none; border: none; width: 0; height: 0; border-left: 4px solid transparent; border-right: 4px solid transparent; border-top: 4px solid #c9d1d9; margin-right: 6px; }
QHeaderView::section {
    background: #21262d;
    color: #8b949e;
    padding: 6px 8px;
    border: 1px solid #30363d;
    border-bottom: none;
    font-size: 11px;
    font-weight: 600;
}
QTableWidget::item:selected { background: #58a6ff; color: #161b22; }
QTableWidget::item { padding: 4px; }

/* ---- frames / cards ---- */
QFrame {
    background: #21262d;
    border: 1px solid #30363d;
    border-radius: 10px;
}
QScrollArea { background: #161b22; border: none; }

/* ---- checkboxes ---- */
QCheckBox { spacing: 8px; color: #c9d1d9; font-size: 12px; }
QCheckBox::indicator {
    background: #0d1117;
    border: 1px solid #30363d;
    border-radius: 4px;
    width: 16px; height: 16px;
}
QCheckBox::indicator:checked { background: #238636; border-color: #2ea043; }
QCheckBox::indicator:hover { border-color: #515966; }

/* ---- sliders ---- */
QSlider::groove:horizontal {
    height: 5px;
    background: #30363d;
    border-radius: 2px;
}
QSlider::handle:horizontal {
    background: #58a6ff;
    border: none;
    border-radius: 6px;
    width: 14px; height: 14px;
    margin: -5px 0;
}
QSlider::handle:horizontal:hover { background: #79c0ff; }

/* ---- scrollbars ---- */
QScrollBar:vertical {
    background: #161b22;
    width: 10px;
    margin: 0;
    border-radius: 5px;
}
QScrollBar::handle:vertical { background: #30363d; border-radius: 5px; min-height: 24px; }
QScrollBar::handle:vertical:hover { background: #515966; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
QScrollBar:horizontal {
    background: #161b22;
    height: 10px;
    margin: 0;
    border-radius: 5px;
}
QScrollBar::handle:horizontal { background: #30363d; border-radius: 5px; min-width: 24px; }
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal { width: 0; }

/* ---- status bar / tooltips ---- */
QStatusBar { background: #161b22; color: #8b949e; border-top: 1px solid #30363d; padding: 4px; }
QToolTip { background: #0d1117; color: #c9d1d9; border: 1px solid #30363d; border-radius: 4px; padding: 4px 8px; }

QAbstractItemView { selection-background-color: #58a6ff; selection-color: #161b22; }
"""

MONOCHROME_QSS = """
QMainWindow { background: #0d0d0d; color: #e0e0e0; }
QWidget { background: #0d0d0d; color: #e0e0e0; }
QLabel { color: #e0e0e0; }

QPushButton {
    background: #1a1a1a;
    color: #e0e0e0;
    border: 1px solid #333333;
    border-radius: 8px;
    padding: 6px 14px;
    min-height: 28px;
    font-size: 12px;
}
QPushButton:hover { background: #2a2a2a; border-color: #4a4a4a; }
QPushButton:pressed { background: #000000; border-color: #4a4a4a; }
QPushButton:disabled { background: #0d0d0d; color: #555; border-color: #333333; }
QPushButton:checked { background: #ffffff; color: #111114; border: 1px solid #ffffff; }

QTabWidget { border: none; }
QTabWidget::pane { border: none; top: 0px; }
QTabBar { background: transparent; border: none; }
QTabBar::tab {
    background: #1a1a1a;
    color: #a0a0a0;
    min-width: 72px;
    min-height: 34px;
    padding: 4px 14px;
    margin-right: 6px;
    border: 1px solid #333333;
    border-bottom: none;
    border-top-left-radius: 10px;
    border-top-right-radius: 10px;
    font-size: 12px;
}
QTabBar::tab:hover { background: #2a2a2a; color: #e0e0e0; border-color: #4a4a4a; }
QTabBar::tab:selected {
    background: #0d0d0d;
    color: #ffffff;
    border: 1px solid #555555;
    border-bottom: 2px solid #0d0d0d;
    margin-bottom: -1px;
}

QLineEdit, QTextEdit, QComboBox, QSpinBox, QDoubleSpinBox, QTableWidget {
    background: #121212;
    color: #e0e0e0;
    border: 1px solid #333333;
    border-radius: 6px;
    padding: 4px 8px;
    min-height: 26px;
}
QLineEdit:focus, QTextEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus {
    border-color: #ffffff;
}
QComboBox::drop-down { border: none; width: 24px; }
QComboBox::down-arrow { border: none; width: 0; height: 0; border-left: 4px solid transparent; border-right: 4px solid transparent; border-top: 4px solid #e0e0e0; margin-right: 6px; }
QHeaderView::section {
    background: #1a1a1a;
    color: #e0e0e0;
    padding: 6px 8px;
    border: 1px solid #333333;
    border-bottom: none;
    font-size: 11px;
    font-weight: 600;
}
QTableWidget::item:selected { background: #333333; color: #ffffff; }
QTableWidget::item { padding: 4px; }

QFrame {
    background: #1a1a1a;
    border: 1px solid #333333;
    border-radius: 10px;
}
QScrollArea { background: #0d0d0d; border: none; }

QCheckBox { spacing: 8px; color: #e0e0e0; font-size: 12px; }
QCheckBox::indicator {
    background: #121212;
    border: 1px solid #333333;
    border-radius: 4px;
    width: 16px; height: 16px;
}
QCheckBox::indicator:checked { background: #ffffff; border-color: #ffffff; }
QCheckBox::indicator:hover { border-color: #555555; }

QSlider::groove:horizontal { height: 5px; background: #333333; border-radius: 2px; }
QSlider::handle:horizontal {
    background: #ffffff; border-radius: 6px;
    width: 14px; height: 14px;
    margin: -5px 0;
}
QSlider::handle:horizontal:hover { background: #f0f0f0; }

QScrollBar:vertical { background: #0d0d0d; width: 10px; margin: 0; border-radius: 5px; }
QScrollBar::handle:vertical { background: #333333; border-radius: 5px; min-height: 24px; }
QScrollBar::handle:vertical:hover { background: #555555; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
QScrollBar:horizontal { background: #0d0d0d; height: 10px; margin: 0; border-radius: 5px; }
QScrollBar::handle:horizontal { background: #333333; border-radius: 5px; min-width: 24px; }
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal { width: 0; }

QStatusBar { background: #0d0d0d; color: #888888; border-top: 1px solid #333333; padding: 4px; }
QToolTip { background: #121212; color: #e0e0e0; border: 1px solid #444444; border-radius: 4px; padding: 4px 8px; }

QAbstractItemView { selection-background-color: #333333; selection-color: #ffffff; }
"""

CHRISTMAS_DARK_QSS = """
QMainWindow { background: #120d0d; color: #f2e9e4; }
QWidget { background: #120d0d; color: #f2e9e4; }
QLabel { color: #f2e9e4; }

QPushButton {
    background: #2a1717;
    color: #f2e9e4;
    border: 1px solid #6b3a3a;
    border-radius: 8px;
    padding: 6px 14px;
    min-height: 28px;
    font-size: 12px;
}
QPushButton:hover { background: #3a1f1f; border-color: #9a4a4a; }
QPushButton:pressed { background: #120d0d; border-color: #9a4a4a; }
QPushButton:disabled { background: #120d0d; color: #6a5a5a; border-color: #4a3333; }
QPushButton:checked { background: #d45044; color: #f7fff9; border: 1px solid #e87966; }

QTabWidget { border: none; }
QTabWidget::pane { border: none; top: 0px; }
QTabBar { background: transparent; border: none; }
QTabBar::tab {
    background: #2a1717;
    color: #cbb8b1;
    min-width: 72px;
    min-height: 34px;
    padding: 4px 14px;
    margin-right: 6px;
    border: 1px solid #6b3a3a;
    border-bottom: none;
    border-top-left-radius: 10px;
    border-top-right-radius: 10px;
    font-size: 12px;
}
QTabBar::tab:hover { background: #3a1f1f; color: #f2e9e4; border-color: #9a4a4a; }
QTabBar::tab:selected {
    background: #120d0d;
    color: #f2e9e4;
    border: 1px solid #9a4a4a;
    border-bottom: 2px solid #120d0d;
    margin-bottom: -1px;
}

QLineEdit, QTextEdit, QComboBox, QSpinBox, QDoubleSpinBox, QTableWidget {
    background: #221313;
    color: #f2e9e4;
    border: 1px solid #6b3a3a;
    border-radius: 6px;
    padding: 4px 8px;
    min-height: 26px;
}
QLineEdit:focus, QTextEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus {
    border-color: #d45044;
}
QComboBox::drop-down { border: none; width: 24px; }
QComboBox::down-arrow { border: none; width: 0; height: 0; border-left: 4px solid transparent; border-right: 4px solid transparent; border-top: 4px solid #f2e9e4; margin-right: 6px; }
QHeaderView::section {
    background: #2a1717;
    color: #f2e9e4;
    padding: 6px 8px;
    border: 1px solid #6b3a3a;
    border-bottom: none;
    font-size: 11px;
    font-weight: 600;
}
QTableWidget::item:selected { background: #d45044; color: #120d0d; }
QTableWidget::item { padding: 4px; }

QFrame {
    background: #1d1212;
    border: 1px solid #5a3333;
    border-radius: 10px;
}
QScrollArea { background: #120d0d; border: none; }

QCheckBox { spacing: 8px; color: #f2e9e4; font-size: 12px; }
QCheckBox::indicator {
    background: #221313;
    border: 1px solid #6b3a3a;
    border-radius: 4px;
    width: 16px; height: 16px;
}
QCheckBox::indicator:checked { background: #d45044; border-color: #e87966; }
QCheckBox::indicator:hover { border-color: #9a4a4a; }

QSlider::groove:horizontal { height: 5px; background: #5a3333; border-radius: 2px; }
QSlider::handle:horizontal {
    background: #d45044; border-radius: 6px;
    width: 14px; height: 14px;
    margin: -5px 0;
}
QSlider::handle:horizontal:hover { background: #e87966; }

QScrollBar:vertical { background: #120d0d; width: 10px; margin: 0; border-radius: 5px; }
QScrollBar::handle:vertical { background: #6b3a3a; border-radius: 5px; min-height: 24px; }
QScrollBar::handle:vertical:hover { background: #9a4a4a; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
QScrollBar:horizontal { background: #120d0d; height: 10px; margin: 0; border-radius: 5px; }
QScrollBar::handle:horizontal { background: #6b3a3a; border-radius: 5px; min-width: 24px; }
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal { width: 0; }

QStatusBar { background: #120d0d; color: #cbb8b1; border-top: 1px solid #4a3333; padding: 4px; }
QToolTip { background: #221313; color: #f2e9e4; border: 1px solid #6b3a3a; border-radius: 4px; padding: 4px 8px; }

QAbstractItemView { selection-background-color: #d45044; selection-color: #120d0d; }
"""

BLUE_QSS = """
QMainWindow { background: #0f1724; color: #e6f0ff; }
QWidget { background: #0f1724; color: #e6f0ff; }
QLabel { color: #e6f0ff; }

QPushButton {
    background: #18263a;
    color: #e6f0ff;
    border: 1px solid #3a5f8f;
    border-radius: 8px;
    padding: 6px 14px;
    min-height: 28px;
    font-size: 12px;
}
QPushButton:hover { background: #223754; border-color: #60a5fa; }
QPushButton:pressed { background: #0f1724; border-color: #60a5fa; }
QPushButton:disabled { background: #0f1724; color: #667a96; border-color: #2a3f5a; }
QPushButton:checked { background: #4da3ff; color: #07111f; border: 1px solid #7ec0ff; }

QTabWidget { border: none; }
QTabWidget::pane { border: none; top: 0px; }
QTabBar { background: transparent; border: none; }
QTabBar::tab {
    background: #18263a;
    color: #94a3b8;
    min-width: 72px;
    min-height: 34px;
    padding: 4px 14px;
    margin-right: 6px;
    border: 1px solid #3a5f8f;
    border-bottom: none;
    border-top-left-radius: 10px;
    border-top-right-radius: 10px;
    font-size: 12px;
}
QTabBar::tab:hover { background: #223754; color: #e6f0ff; border-color: #60a5fa; }
QTabBar::tab:selected {
    background: #0f1724;
    color: #60a5fa;
    border: 1px solid #60a5fa;
    border-bottom: 2px solid #0f1724;
    margin-bottom: -1px;
}

QLineEdit, QTextEdit, QComboBox, QSpinBox, QDoubleSpinBox, QTableWidget {
    background: #162235;
    color: #e6f0ff;
    border: 1px solid #3a5f8f;
    border-radius: 6px;
    padding: 4px 8px;
    min-height: 26px;
}
QLineEdit:focus, QTextEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus {
    border-color: #60a5fa;
}
QComboBox::drop-down { border: none; width: 24px; }
QComboBox::down-arrow { border: none; width: 0; height: 0; border-left: 4px solid transparent; border-right: 4px solid transparent; border-top: 4px solid #e6f0ff; margin-right: 6px; }
QHeaderView::section {
    background: #18263a;
    color: #e6f0ff;
    padding: 6px 8px;
    border: 1px solid #3a5f8f;
    border-bottom: none;
    font-size: 11px;
    font-weight: 600;
}
QTableWidget::item:selected { background: #223754; color: #ffffff; }
QTableWidget::item { padding: 4px; }

QFrame {
    background: #162235;
    border: 1px solid #34547f;
    border-radius: 10px;
}
QScrollArea { background: #0f1724; border: none; }

QCheckBox { spacing: 8px; color: #e6f0ff; font-size: 12px; }
QCheckBox::indicator {
    background: #162235;
    border: 1px solid #3a5f8f;
    border-radius: 4px;
    width: 16px; height: 16px;
}
QCheckBox::indicator:checked { background: #4da3ff; border-color: #7ec0ff; }
QCheckBox::indicator:hover { border-color: #60a5fa; }

QSlider::groove:horizontal { height: 5px; background: #34547f; border-radius: 2px; }
QSlider::handle:horizontal {
    background: #4da3ff; border-radius: 6px;
    width: 14px; height: 14px;
    margin: -5px 0;
}
QSlider::handle:horizontal:hover { background: #7ec0ff; }

QScrollBar:vertical { background: #0f1724; width: 10px; margin: 0; border-radius: 5px; }
QScrollBar::handle:vertical { background: #3a5f8f; border-radius: 5px; min-height: 24px; }
QScrollBar::handle:vertical:hover { background: #60a5fa; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
QScrollBar:horizontal { background: #0f1724; height: 10px; margin: 0; border-radius: 5px; }
QScrollBar::handle:horizontal { background: #3a5f8f; border-radius: 5px; min-width: 24px; }
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal { width: 0; }

QStatusBar { background: #0f1724; color: #94a3b8; border-top: 1px solid #2a3f5a; padding: 4px; }
QToolTip { background: #162235; color: #e6f0ff; border: 1px solid #3a5f8f; border-radius: 4px; padding: 4px 8px; }

QAbstractItemView { selection-background-color: #4da3ff; selection-color: #07111f; }
"""

# ---------------------------------------------------------------------------
# Graphite: primary #302E31 on the ColorBase shade ramp
# ---------------------------------------------------------------------------

_GRAPHITE_MAP = {
    "#0d0d0d": "#131214",  # window
    "#000000": "#0A090A",  # pressed
    "#121212": "#0A090A",  # inputs
    "#111114": "#0A090A",  # text on light fills
    "#1a1a1a": "#262527",  # buttons, tabs, headers
    "#2a2a2a": "#302E31",  # hover (primary)
    "#333333": "#302E31",  # borders (primary)
    "#444444": "#59585A",
    "#4a4a4a": "#59585A",  # hover borders
    "#555555": "#59585A",
    "#555": "#59585A",     # disabled text
    "#888888": "#838283",
    "#a0a0a0": "#ACABAD",  # secondary text
    "#e0e0e0": "#D6D5D6",  # main text
    "#ffffff": "#D6D5D6",  # accent
    "#f0f0f0": "#ACABAD",  # slider hover
}

GRAPHITE_QSS = re.sub(
    r"#[0-9a-fA-F]+", lambda m: _GRAPHITE_MAP.get(m.group(0), m.group(0)), MONOCHROME_QSS
) + """
QCheckBox, QSlider { background: transparent; }
QFrame { background: #1D1C1D; }
QLabel { background: transparent; border: none; }
QTabBar::tab:selected { background: #302E31; color: #D6D5D6; border: 1px solid #59585A; border-bottom: 2px solid #302E31; }
"""

DEFAULT_CUSTOM_COLORS = {
    "bg": "#131214",
    "surface": "#262527",
    "text": "#D6D5D6",
    "accent": "#ACABAD",
    "border": "#302E31",
}


def _normalize_hex_color(value, fallback):
    try:
        c = QColor(str(value))
        if c.isValid():
            return c.name()
    except Exception:
        pass
    return fallback


def _mix_hex(a, b, t):
    ca, cb = QColor(a), QColor(b)
    t = max(0.0, min(1.0, float(t)))
    r = round(ca.red() * (1 - t) + cb.red() * t)
    g = round(ca.green() * (1 - t) + cb.green() * t)
    bch = round(ca.blue() * (1 - t) + cb.blue() * t)
    return QColor(r, g, bch).name()


def _contrast_text(color):
    c = QColor(color)
    lum = (0.299 * c.red() + 0.587 * c.green() + 0.114 * c.blue()) / 255.0
    return "#111111" if lum > 0.6 else "#f5f5f5"


def _build_custom_qss(colors):
    c = {k: _normalize_hex_color(colors.get(k), v) for k, v in DEFAULT_CUSTOM_COLORS.items()}
    bg = c["bg"]
    surface = c["surface"]
    text = c["text"]
    accent = c["accent"]
    border = c["border"]
    hover = _mix_hex(surface, accent, 0.18)
    pressed = _mix_hex(bg, "#000000", 0.35)
    selected = _mix_hex(surface, accent, 0.28)
    accent_text = _contrast_text(accent)
    muted = _mix_hex(text, bg, 0.55)
    groove = _mix_hex(border, bg, 0.25)
    return f"""
QMainWindow {{ background: {bg}; color: {text}; }}
QWidget {{ background: {bg}; color: {text}; }}
QLabel {{ color: {text}; }}

QPushButton {{
    background: {surface}; color: {text};
    border: 1px solid {border}; border-radius: 8px;
    padding: 6px 14px; min-height: 28px; font-size: 12px;
}}
QPushButton:hover {{ background: {hover}; border-color: {accent}; }}
QPushButton:pressed {{ background: {pressed}; border-color: {accent}; }}
QPushButton:disabled {{ background: {bg}; color: {muted}; border-color: {border}; }}
QPushButton:checked {{ background: {accent}; color: {accent_text}; border: 1px solid {accent}; }}

QTabWidget {{ border: none; }}
QTabWidget::pane {{ border: none; top: 0px; }}
QTabBar {{ background: transparent; border: none; }}
QTabBar::tab {{
    background: {surface}; color: {muted};
    min-width: 72px; min-height: 34px;
    padding: 4px 14px; margin-right: 6px;
    border: 1px solid {border}; border-bottom: none;
    border-top-left-radius: 10px; border-top-right-radius: 10px;
    font-size: 12px;
}}
QTabBar::tab:hover {{ background: {hover}; color: {text}; border-color: {accent}; }}
QTabBar::tab:selected {{
    background: {bg}; color: {accent};
    border: 1px solid {accent};
    border-bottom: 2px solid {bg}; margin-bottom: -1px;
}}

QLineEdit, QTextEdit, QComboBox, QSpinBox, QDoubleSpinBox, QTableWidget {{
    background: {bg}; color: {text};
    border: 1px solid {border}; border-radius: 6px;
    padding: 4px 8px; min-height: 26px;
}}
QLineEdit:focus, QTextEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus {{
    border-color: {accent};
}}
QComboBox::drop-down {{ border: none; width: 24px; }}
QComboBox::down-arrow {{ border: none; width: 0; height: 0;
    border-left: 4px solid transparent; border-right: 4px solid transparent;
    border-top: 4px solid {text}; margin-right: 6px; }}
QHeaderView::section {{
    background: {surface}; color: {text};
    padding: 6px 8px; border: 1px solid {border}; border-bottom: none;
    font-size: 11px; font-weight: 600;
}}
QTableWidget::item:selected {{ background: {selected}; color: {accent_text}; }}
QTableWidget::item {{ padding: 4px; }}

QFrame {{ background: {surface}; border: 1px solid {border}; border-radius: 10px; }}
QScrollArea {{ background: {bg}; border: none; }}

QCheckBox {{ spacing: 8px; color: {text}; font-size: 12px; }}
QCheckBox::indicator {{
    background: {bg}; border: 1px solid {border}; border-radius: 4px;
    width: 16px; height: 16px;
}}
QCheckBox::indicator:checked {{ background: {accent}; border-color: {accent}; }}
QCheckBox::indicator:hover {{ border-color: {accent}; }}

QSlider::groove:horizontal {{ height: 5px; background: {groove}; border-radius: 2px; }}
QSlider::handle:horizontal {{
    background: {accent}; border-radius: 6px;
    width: 14px; height: 14px; margin: -5px 0;
}}
QSlider::handle:horizontal:hover {{ background: {accent}; }}

QScrollBar:vertical {{ background: {bg}; width: 10px; margin: 0; border-radius: 5px; }}
QScrollBar::handle:vertical {{ background: {border}; border-radius: 5px; min-height: 24px; }}
QScrollBar::handle:vertical:hover {{ background: {accent}; }}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height: 0; }}
QScrollBar:horizontal {{ background: {bg}; height: 10px; margin: 0; border-radius: 5px; }}
QScrollBar::handle:horizontal {{ background: {border}; border-radius: 5px; min-width: 24px; }}
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {{ width: 0; }}

QStatusBar {{ background: {bg}; color: {muted}; border-top: 1px solid {border}; padding: 4px; }}
QToolTip {{ background: {surface}; color: {text}; border: 1px solid {border}; border-radius: 4px; padding: 4px 8px; }}

QAbstractItemView {{ selection-background-color: {selected}; selection-color: {accent_text}; }}
"""


THEMES = {
    "Graphite": GRAPHITE_QSS,
    "Monochrome": MONOCHROME_QSS,
    "Noctalia": NOCTALIA_QSS,
    "Christmas Dark": CHRISTMAS_DARK_QSS,
    "Blue": BLUE_QSS,
    "Custom": None,  # built from settings["custom_theme"]
}

# Classic mode: slightly larger buttons / tabs for a denser "studio" feel.
CLASSIC_QSS_PATCH = """
/* Classic UI mode — slightly larger touch targets */
QPushButton { padding: 8px 18px; min-height: 34px; }
QTabBar::tab { min-width: 72px; min-height: 38px; padding: 5px 16px; margin-right: 8px; border-radius: 12px; font-size: 11px; }
"""
