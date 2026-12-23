"""Theme definitions and helpers for the Ayecam Qt UI."""

from PyQt6.QtGui import QColor

NOCTALIA_QSS = """
QMainWindow { background: #1a1a2e; color: #e0e0ff; }
QWidget { background: #1a1a2e; color: #e0e0ff; }
QLabel { color: #e0e0ff; }
QPushButton {
    background: #2a2a3e; color: #e0e0ff;
    border: 1px solid #4a4a6a; border-radius: 8px;
    padding: 4px 8px;
}
QPushButton:hover { background: #3a3a4e; }
QPushButton:pressed { background: #1a1a2e; }
QPushButton:disabled { background: #1a1a2e; color: #555; }
QPushButton:checked { background: #e0e0ff; color: #111114; }
QTabWidget { border: none; }
QTabWidget::pane { border: none; top: 0px; }
QTabBar { background: transparent; border: none; }
QTabBar::tab {
    background: #2a2a3e; color: #e0e0ff;
    min-width: 54px;
    min-height: 24px;
    padding: 3px 10px;
    margin-right: 4px;
    border: none;
    border-radius: 12px;
}
QTabBar::tab:hover { background: #3a3a4e; }
QTabBar::tab:selected { background: #e0e0ff; color: #111114; }
QLineEdit, QTextEdit, QComboBox, QTableWidget, QSpinBox, QDoubleSpinBox {
    background: #2a2a3e; color: #e0e0ff;
    border: 1px solid #4a4a6a; border-radius: 6px; padding: 4px;
}
QComboBox::drop-down { border: none; }
QHeaderView::section {
    background: #2a2a3e; color: #e0e0ff;
    padding: 4px; border: 1px solid #4a4a6a;
}
QTableWidget::item:selected { background: #3a3a4e; }
QFrame { background: #2a2a3e; border: 1px solid #4a4a6a; border-radius: 8px; }
QScrollArea { background: #1a1a2e; border: none; }
QCheckBox { spacing: 6px; }
QCheckBox::indicator {
    background: #2a2a3e; border: 1px solid #4a4a6a; border-radius: 3px;
    width: 14px; height: 14px;
}
QCheckBox::indicator:checked { background: #e0e0ff; }
QSlider::groove:horizontal { height: 4px; background: #4a4a6a; border-radius: 2px; }
QSlider::handle:horizontal {
    background: #e0e0ff; border-radius: 7px; width: 14px; height: 14px; margin: -5px 0;
}
QScrollBar:vertical { background: #1a1a2e; width: 10px; margin: 0; }
QScrollBar::handle:vertical { background: #4a4a6a; border-radius: 5px; min-height: 24px; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
"""

MONOCHROME_QSS = """
QMainWindow { background: #0a0a0a; color: #e0e0e0; }
QWidget { background: #0a0a0a; color: #e0e0e0; }
QLabel { color: #e0e0e0; }
QPushButton {
    background: #1a1a1a; color: #e0e0e0;
    border: 1px solid #333333; border-radius: 8px;
    padding: 4px 8px;
}
QPushButton:hover { background: #2a2a2a; }
QPushButton:pressed { background: #000000; }
QPushButton:disabled { background: #0a0a0a; color: #555; }
QPushButton:checked { background: #ffffff; color: #111114; }
QTabWidget { border: none; }
QTabWidget::pane { border: none; top: 0px; }
QTabBar { background: transparent; border: none; }
QTabBar::tab {
    background: #1a1a1a; color: #e0e0e0;
    min-width: 54px;
    min-height: 24px;
    padding: 3px 10px;
    margin-right: 4px;
    border: none;
    border-radius: 12px;
}
QTabBar::tab:hover { background: #2a2a2a; }
QTabBar::tab:selected { background: #ffffff; color: #111114; }
QLineEdit, QTextEdit, QComboBox, QTableWidget, QSpinBox, QDoubleSpinBox {
    background: #1a1a1a; color: #e0e0e0;
    border: 1px solid #333333; border-radius: 6px; padding: 4px;
}
QComboBox::drop-down { border: none; }
QHeaderView::section {
    background: #1a1a1a; color: #e0e0e0;
    padding: 4px; border: 1px solid #333333;
}
QTableWidget::item:selected { background: #2a2a2a; }
QFrame { background: #1a1a1a; border: 1px solid #333333; border-radius: 8px; }
QScrollArea { background: #0a0a0a; border: none; }
QCheckBox { spacing: 6px; }
QCheckBox::indicator {
    background: #1a1a1a; border: 1px solid #333333; border-radius: 3px;
    width: 14px; height: 14px;
}
QCheckBox::indicator:checked { background: #ffffff; }
QSlider::groove:horizontal { height: 4px; background: #333333; border-radius: 2px; }
QSlider::handle:horizontal {
    background: #ffffff; border-radius: 7px; width: 14px; height: 14px; margin: -5px 0;
}
QScrollBar:vertical { background: #0a0a0a; width: 10px; margin: 0; }
QScrollBar::handle:vertical { background: #333333; border-radius: 5px; min-height: 24px; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
"""

CHRISTMAS_DARK_QSS = """
QMainWindow { background: #120d0d; color: #f2e9e4; }
QWidget { background: #120d0d; color: #f2e9e4; }
QLabel { color: #f2e9e4; }
QPushButton {
    background: #2a1717; color: #f2e9e4;
    border: 1px solid #6b3a3a; border-radius: 8px;
    padding: 4px 8px;
}
QPushButton:hover { background: #3a1f1f; }
QPushButton:pressed { background: #120d0d; }
QPushButton:disabled { background: #120d0d; color: #6a5a5a; }
QPushButton:checked { background: #2f7d4a; color: #f7fff9; border: 1px solid #7fd09a; }
QTabWidget { border: none; }
QTabWidget::pane { border: none; top: 0px; }
QTabBar { background: transparent; border: none; }
QTabBar::tab {
    background: #2a1717; color: #f2e9e4;
    min-width: 54px;
    min-height: 24px;
    padding: 3px 10px;
    margin-right: 4px;
    border: none;
    border-radius: 12px;
}
QTabBar::tab:hover { background: #3a1f1f; }
QTabBar::tab:selected { background: #b33a3a; color: #fff7f7; }
QLineEdit, QTextEdit, QComboBox, QTableWidget, QSpinBox, QDoubleSpinBox {
    background: #221313; color: #f2e9e4;
    border: 1px solid #6b3a3a; border-radius: 6px; padding: 4px;
}
QComboBox::drop-down { border: none; }
QHeaderView::section {
    background: #2a1717; color: #f2e9e4;
    padding: 4px; border: 1px solid #6b3a3a;
}
QTableWidget::item:selected { background: #3a1f1f; }
QFrame { background: #1d1212; border: 1px solid #5a3333; border-radius: 8px; }
QScrollArea { background: #120d0d; border: none; }
QCheckBox { spacing: 6px; }
QCheckBox::indicator {
    background: #221313; border: 1px solid #6b3a3a; border-radius: 3px;
    width: 14px; height: 14px;
}
QCheckBox::indicator:checked { background: #2f7d4a; }
QSlider::groove:horizontal { height: 4px; background: #5a3333; border-radius: 2px; }
QSlider::handle:horizontal {
    background: #d9b26a; border-radius: 7px; width: 14px; height: 14px; margin: -5px 0;
}
QScrollBar:vertical { background: #120d0d; width: 10px; margin: 0; }
QScrollBar::handle:vertical { background: #6b3a3a; border-radius: 5px; min-height: 24px; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
"""

BLUE_QSS = """
QMainWindow { background: #0f1724; color: #e6f0ff; }
QWidget { background: #0f1724; color: #e6f0ff; }
QLabel { color: #e6f0ff; }
QPushButton {
    background: #18263a; color: #e6f0ff;
    border: 1px solid #3a5f8f; border-radius: 8px;
    padding: 4px 8px;
}
QPushButton:hover { background: #223754; }
QPushButton:pressed { background: #0f1724; }
QPushButton:disabled { background: #0f1724; color: #667a96; }
QPushButton:checked { background: #4da3ff; color: #07111f; border: 1px solid #7ec0ff; }
QTabWidget { border: none; }
QTabWidget::pane { border: none; top: 0px; }
QTabBar { background: transparent; border: none; }
QTabBar::tab {
    background: #18263a; color: #e6f0ff;
    min-width: 54px;
    min-height: 24px;
    padding: 3px 10px;
    margin-right: 4px;
    border: none;
    border-radius: 12px;
}
QTabBar::tab:hover { background: #223754; }
QTabBar::tab:selected { background: #4da3ff; color: #07111f; }
QLineEdit, QTextEdit, QComboBox, QTableWidget, QSpinBox, QDoubleSpinBox {
    background: #162235; color: #e6f0ff;
    border: 1px solid #3a5f8f; border-radius: 6px; padding: 4px;
}
QComboBox::drop-down { border: none; }
QHeaderView::section {
    background: #18263a; color: #e6f0ff;
    padding: 4px; border: 1px solid #3a5f8f;
}
QTableWidget::item:selected { background: #223754; }
QFrame { background: #162235; border: 1px solid #34547f; border-radius: 8px; }
QScrollArea { background: #0f1724; border: none; }
QCheckBox { spacing: 6px; }
QCheckBox::indicator {
    background: #162235; border: 1px solid #3a5f8f; border-radius: 3px;
    width: 14px; height: 14px;
}
QCheckBox::indicator:checked { background: #4da3ff; }
QSlider::groove:horizontal { height: 4px; background: #34547f; border-radius: 2px; }
QSlider::handle:horizontal {
    background: #8fd0ff; border-radius: 7px; width: 14px; height: 14px; margin: -5px 0;
}
QScrollBar:vertical { background: #0f1724; width: 10px; margin: 0; }
QScrollBar::handle:vertical { background: #3a5f8f; border-radius: 5px; min-height: 24px; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
"""

DEFAULT_CUSTOM_COLORS = {
    "bg": "#0a0a0a",
    "surface": "#1a1a1a",
    "text": "#e0e0e0",
    "accent": "#ffffff",
    "border": "#333333",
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
    padding: 4px 8px;
}}
QPushButton:hover {{ background: {hover}; }}
QPushButton:pressed {{ background: {pressed}; }}
QPushButton:disabled {{ background: {bg}; color: {muted}; }}
QPushButton:checked {{ background: {accent}; color: {accent_text}; border: 1px solid {accent}; }}
QTabWidget {{ border: none; }}
QTabWidget::pane {{ border: none; top: 0px; }}
QTabBar {{ background: transparent; border: none; }}
QTabBar::tab {{
    background: {surface}; color: {text};
    min-width: 54px; min-height: 24px;
    padding: 3px 10px; margin-right: 4px;
    border: none; border-radius: 12px;
}}
QTabBar::tab:hover {{ background: {hover}; }}
QTabBar::tab:selected {{ background: {accent}; color: {accent_text}; }}
QLineEdit, QTextEdit, QComboBox, QTableWidget, QSpinBox, QDoubleSpinBox {{
    background: {surface}; color: {text};
    border: 1px solid {border}; border-radius: 6px; padding: 4px;
}}
QComboBox::drop-down {{ border: none; }}
QHeaderView::section {{
    background: {surface}; color: {text};
    padding: 4px; border: 1px solid {border};
}}
QTableWidget::item:selected {{ background: {selected}; }}
QFrame {{ background: {surface}; border: 1px solid {border}; border-radius: 8px; }}
QScrollArea {{ background: {bg}; border: none; }}
QCheckBox {{ spacing: 6px; }}
QCheckBox::indicator {{
    background: {surface}; border: 1px solid {border}; border-radius: 3px;
    width: 14px; height: 14px;
}}
QCheckBox::indicator:checked {{ background: {accent}; }}
QSlider::groove:horizontal {{ height: 4px; background: {groove}; border-radius: 2px; }}
QSlider::handle:horizontal {{
    background: {accent}; border-radius: 7px; width: 14px; height: 14px; margin: -5px 0;
}}
QScrollBar:vertical {{ background: {bg}; width: 10px; margin: 0; }}
QScrollBar::handle:vertical {{ background: {border}; border-radius: 5px; min-height: 24px; }}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height: 0; }}
"""


THEMES = {
    "Monochrome": MONOCHROME_QSS,
    "Noctalia": NOCTALIA_QSS,
    "Christmas Dark": CHRISTMAS_DARK_QSS,
    "Blue": BLUE_QSS,
    "Custom": None,  # built from settings["custom_theme"]
}

CLASSIC_QSS_PATCH = """
/* OG button/tab sizing for Classic UI mode */
QPushButton { padding: 8px 16px; }
QTabBar::tab { min-width: 54px; min-height: 30px; padding: 4px 14px; margin-right: 6px; border-radius: 15px; font-size: 10px; }
"""
