"""UI tab builders (mixed into CarpQt).

Ownership (split plan): Person B (UI/settings).
This is a mechanical extraction to keep ui_window.py smaller.
"""

from __future__ import annotations

import copy
import json
import os
import time
import urllib.parse

import cv2
import numpy as np

from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QPushButton, QComboBox, QLineEdit, QTextEdit, QTabWidget,
    QTableWidget, QTableWidgetItem, QFileDialog, QFrame, QGridLayout,
    QListWidget, QListWidgetItem, QScrollArea, QCheckBox, QSlider,
    QDoubleSpinBox, QSpinBox, QColorDialog, QMessageBox, QHeaderView,
    QSizePolicy, QButtonGroup, QStyle, QStyleOptionTab, QTabBar,
)
from PyQt6.QtGui import QColor, QDesktopServices, QPixmap, QImage, QIcon
from PyQt6.QtCore import Qt, QUrl, QSize
from PyQt6 import sip

from pipeline import platform as platform_layer
from app.config import HERE, GESTURE_HOLD_SECONDS, TRIGGER_MODES, EFFECTS_DIR
from engine.gestures import save_bindings
from ui.settings_store import (
    ALERT_SOUND, API_PORT, PRESETS_FILE, SETTINGS_FILE, SOUNDS_FILE,
    _play_sound_file, _stop_all_sounds,
)
from ui.themes import THEMES, _normalize_hex_color, DEFAULT_CUSTOM_COLORS, _contrast_text

import sys
if str(EFFECTS_DIR) not in sys.path:
    sys.path.insert(0, str(EFFECTS_DIR))
try:
    import text_overlay as text_overlay_fonts
except Exception:
    text_overlay_fonts = None



def _widget_alive(widget) -> bool:
    """A deleted Qt wrapper still compares non-None, so ask sip directly."""
    if widget is None:
        return False
    try:
        return not sip.isdeleted(widget)
    except Exception:
        return False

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



class TabsMixin:
    def _build_text_overlay_panel(self, compact: bool = False):
        # Text Overlay: topmost, draggable, and loud if you leave it on.
        txt = QFrame()
        txt_lay = QVBoxLayout(txt)
        txt_lay.addWidget(QLabel("Text Overlay"))
        _txt_btn = QPushButton(f"{self.TOGGLE_LABELS['text_overlay']}: OFF")
        _txt_btn.clicked.connect(
            lambda _c=False: self._toggle_effect("text_overlay"))
        txt_lay.addWidget(_txt_btn)
        self._toggle_buttons["text_overlay"] = _txt_btn
        txt_lay.addWidget(QLabel("Enter text (appears over everything):"))
        self.text_overlay_edit = QLineEdit()
        self.text_overlay_edit.setPlaceholderText("Your text here...")
        self.text_overlay_edit.setText(str(
            self.settings.get("text_overlay_text", "")))
        self.text_overlay_edit.textChanged.connect(self._on_text_overlay_text_changed)
        txt_lay.addWidget(self.text_overlay_edit)

        # Font size, because 4px is a cry for help and 512px is a lifestyle.
        size_row = QHBoxLayout()
        size_row.addWidget(QLabel("Size (px):" if not compact else "Size:"))
        self.text_overlay_size_spin = QSpinBox()
        self.text_overlay_size_spin.setRange(4, 512)
        self.text_overlay_size_spin.setSingleStep(1)
        self.text_overlay_size_spin.setValue(int(
            self.settings.get("text_overlay_size", 32)))
        self.text_overlay_size_spin.setFixedWidth(72 if compact else 90)
        size_row.addWidget(self.text_overlay_size_spin)
        size_row.addStretch(1)
        txt_lay.addLayout(size_row)
        self.text_overlay_size_spin.valueChanged.connect(
            self._on_text_overlay_size_changed)

        # Pick a color with actual contrast, please.

        color_row = QHBoxLayout()
        color_row.addWidget(QLabel("Color:"))
        self.text_overlay_color_btn = QPushButton()
        self.text_overlay_color_btn.setFixedSize(28, 24)
        _c = self.settings.get("text_overlay_color", [255, 255, 255])
        self.text_overlay_color = tuple(int(v) for v in _c)
        self.text_overlay_color_btn.setStyleSheet(
            f"background-color: rgb({self.text_overlay_color[0]},"
            f"{self.text_overlay_color[1]},{self.text_overlay_color[2]});")
        color_row.addWidget(self.text_overlay_color_btn)
        color_row.addWidget(QLabel("click to pick"))
        color_row.addStretch(1)
        txt_lay.addLayout(color_row)
        self.text_overlay_color_btn.clicked.connect(
            self._on_text_overlay_color_picked)

        # Font family and the usual typography suspects.
        font_row = QHBoxLayout()
        font_row.addWidget(QLabel("Font:"))
        self.text_overlay_font_combo = QComboBox()
        self.text_overlay_font_combo.setToolTip(
            "Choose an installed font; drag a corner of the text box on the "
            "preview to resize the text.")
        self.text_overlay_font_combo.addItem("(Default)", "")
        _installed_fonts = (text_overlay_fonts.available_fonts()
                            if text_overlay_fonts is not None else [])
        for _fam in _installed_fonts:
            self.text_overlay_font_combo.addItem(_fam, _fam)
        _saved_font = str(self.settings.get("text_overlay_font", ""))
        _font_idx = self.text_overlay_font_combo.findData(_saved_font)
        if _font_idx < 0:
            _font_idx = 0
            self.settings["text_overlay_font"] = ""
        self.text_overlay_font_combo.setCurrentIndex(_font_idx)
        self.text_overlay_font_combo.currentIndexChanged.connect(
            self._on_text_overlay_font_selected)
        font_row.addWidget(self.text_overlay_font_combo, 1)
        flags_row = QHBoxLayout() if compact else font_row
        if compact:
            txt_lay.addLayout(flags_row)
        self.text_overlay_bold_cb = QCheckBox("Bold")
        self.text_overlay_bold_cb.setChecked(bool(
            self.settings.get("text_overlay_bold", False)))
        self.text_overlay_bold_cb.stateChanged.connect(
            self._on_text_overlay_bold_changed)
        flags_row.addWidget(self.text_overlay_bold_cb)
        self.text_overlay_italic_cb = QCheckBox("Italic")
        self.text_overlay_italic_cb.setChecked(bool(
            self.settings.get("text_overlay_italic", False)))
        self.text_overlay_italic_cb.stateChanged.connect(
            self._on_text_overlay_italic_changed)
        flags_row.addWidget(self.text_overlay_italic_cb)
        self.text_overlay_shadow_cb = QCheckBox("Shadow")
        self.text_overlay_shadow_cb.setChecked(bool(
            self.settings.get("text_overlay_shadow", False)))
        self.text_overlay_shadow_cb.stateChanged.connect(
            self._on_text_overlay_shadow_changed)
        flags_row.addWidget(self.text_overlay_shadow_cb)
        flags_row.addStretch(1)
        align_row = QHBoxLayout()
        align_row.addWidget(QLabel("Align:"))
        self.text_overlay_align_combo = QComboBox()
        for label, val in (("Left", "left"), ("Center", "center"), ("Right", "right")):
            self.text_overlay_align_combo.addItem(label, val)
        idx = self.text_overlay_align_combo.findData(
            str(self.settings.get("text_overlay_align", "left")))
        if idx >= 0:
            self.text_overlay_align_combo.setCurrentIndex(idx)
        self.text_overlay_align_combo.currentIndexChanged.connect(
            self._on_text_overlay_align_changed)
        align_row.addWidget(self.text_overlay_align_combo)
        align_row.addStretch(1)
        txt_lay.addLayout(align_row)
        txt_lay.addLayout(font_row)

        # Manual drag position: frame pixels, not vibes.
        offset_row = QHBoxLayout()
        x_label = "X:" if compact else "Position X:"
        y_label = "Y:" if compact else "Position Y:"
        spin_w = 68 if compact else 90
        reset_label = "Reset" if compact else "Reset position"
        reset_w = 64 if compact else 100
        offset_row.addWidget(QLabel(x_label))
        self.text_overlay_offset_x_spin = QSpinBox()
        self.text_overlay_offset_x_spin.setRange(-4096, 4096)
        self.text_overlay_offset_x_spin.setSingleStep(10)
        self.text_overlay_offset_x_spin.setValue(int(
            self.settings.get("text_overlay_pos_x", 0)))
        self.text_overlay_offset_x_spin.setFixedWidth(spin_w)
        offset_row.addWidget(self.text_overlay_offset_x_spin)
        offset_row.addWidget(QLabel(y_label))
        self.text_overlay_offset_y_spin = QSpinBox()
        self.text_overlay_offset_y_spin.setRange(-4096, 4096)
        self.text_overlay_offset_y_spin.setSingleStep(10)
        self.text_overlay_offset_y_spin.setValue(int(
            self.settings.get("text_overlay_pos_y", 0)))
        self.text_overlay_offset_y_spin.setFixedWidth(spin_w)
        offset_row.addWidget(self.text_overlay_offset_y_spin)
        reset_txt_btn = QPushButton(reset_label)
        reset_txt_btn.setFixedWidth(reset_w)
        reset_txt_btn.clicked.connect(self._on_text_overlay_offset_reset)
        offset_row.addWidget(reset_txt_btn)
        offset_row.addStretch(1)
        txt_lay.addLayout(offset_row)
        self.text_overlay_offset_x_spin.valueChanged.connect(
            self._on_text_overlay_offset_changed)
        self.text_overlay_offset_y_spin.valueChanged.connect(
            self._on_text_overlay_offset_changed)

        return txt

    def _og_build_gestures_tab(self):
        tab = QWidget()
        t = QHBoxLayout(tab)
        t.setContentsMargins(8, 8, 8, 8)
        toggles = QFrame()
        toggles_lay = QVBoxLayout(toggles)
        toggles_lay.setContentsMargins(6, 6, 6, 6)
        toggles_lay.addWidget(QLabel("Hand controls"))

        self.gestures_enabled_cb = QCheckBox("Enable hand gesture effects")
        self.gestures_enabled_cb.setChecked(bool(self.settings.get("gestures_enabled", True)))
        self.gestures_enabled_cb.toggled.connect(self._on_gestures_enabled_toggled)
        toggles_lay.addWidget(self.gestures_enabled_cb)

        t.addWidget(toggles, 0, Qt.AlignmentFlag.AlignTop)
        side = QVBoxLayout()
        t.addLayout(side, 1)

        self.gesture_table = QTableWidget(0, 4)
        self.gesture_table.setHorizontalHeaderLabels(
            ["Gesture", "Effect", "Active", "Mode"])
        hdr = self.gesture_table.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        hdr.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(3, QHeaderView.ResizeMode.Fixed)
        self.gesture_table.setColumnWidth(3, 144)
        self.gesture_table.setMinimumWidth(320)
        self.gesture_table.verticalHeader().setVisible(False)
        hdr.hide()
        self.gesture_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        side.addWidget(self.gesture_table, 1)
        btn_row = QHBoxLayout()
        save_btn = QPushButton("Save Bindings")
        save_btn.clicked.connect(self._save_bindings)
        reset_btn = QPushButton("Reset to Defaults")
        reset_btn.clicked.connect(self._reset_bindings)
        btn_row.addWidget(save_btn)
        btn_row.addWidget(reset_btn)
        toggles_lay.addLayout(btn_row)
        self._rebuild_gesture_rows()
        return tab

    def _og_build_air_tab(self):
        tab = QWidget()
        t = QVBoxLayout(tab)
        t.setContentsMargins(8, 8, 8, 8)
        toggles = QFrame()
        toggles_lay = QVBoxLayout(toggles)
        toggles_lay.setContentsMargins(10, 8, 10, 8)
        self.air_draw_enabled_cb = QCheckBox("Enable air draw / erase")
        self.air_draw_enabled_cb.setChecked(bool(self.settings.get("air_draw_enabled", False)))
        self.air_draw_enabled_cb.toggled.connect(self._on_air_draw_enabled_toggled)
        toggles_lay.addWidget(self.air_draw_enabled_cb)

        air_mode_row = QHBoxLayout()
        air_mode_row.addWidget(QLabel("Tool:"))
        self.air_draw_draw_btn = QPushButton("Draw")
        self.air_draw_draw_btn.setCheckable(True)
        self.air_draw_draw_btn.setToolTip("Draw mode: pinch thumb+index")
        self.air_draw_erase_btn = QPushButton("Erase")
        self.air_draw_erase_btn.setCheckable(True)
        self.air_draw_erase_btn.setToolTip("Erase mode: closed fist")
        self.air_draw_auto_btn = QPushButton("Auto")
        self.air_draw_auto_btn.setCheckable(True)
        self.air_draw_auto_btn.setToolTip("Auto: pinch to draw, closed fist to erase")
        _am = str(self.settings.get("air_draw_mode", "draw"))
        self.air_draw_draw_btn.setChecked(_am == "draw")
        self.air_draw_erase_btn.setChecked(_am == "erase")
        self.air_draw_auto_btn.setChecked(_am == "auto")
        if _am not in ("draw", "erase", "auto"):
            self.air_draw_draw_btn.setChecked(True)
        self.air_draw_draw_btn.toggled.connect(self._on_air_draw_tool_toggled)
        self.air_draw_erase_btn.toggled.connect(self._on_air_draw_tool_toggled)
        self.air_draw_auto_btn.toggled.connect(self._on_air_draw_tool_toggled)
        tools = (self.air_draw_draw_btn, self.air_draw_erase_btn, self.air_draw_auto_btn)
        group = QButtonGroup(toggles)
        for tool in tools:
            group.addButton(tool)
        air_mode_row.addWidget(SegSwitch(tools))
        air_mode_row.addStretch(1)
        toggles_lay.addLayout(air_mode_row)

        air_row = QHBoxLayout()
        air_row.addWidget(QLabel("Stroke:"))
        self.air_draw_color_btn = QPushButton()
        self.air_draw_color_btn.setFixedWidth(28)
        self.air_draw_color_btn.setToolTip("Pick air draw stroke color (applies to new lines)")
        self._update_air_draw_color_btn()
        self.air_draw_color_btn.clicked.connect(self._on_air_draw_color_picked)
        air_row.addWidget(self.air_draw_color_btn)
        air_row.addWidget(QLabel("Thickness:"))
        self.air_draw_thickness_spin = QSpinBox()
        self.air_draw_thickness_spin.setRange(1, 80)
        self.air_draw_thickness_spin.setValue(max(1, int(self.settings.get("air_draw_thickness", 4))))
        self.air_draw_thickness_spin.setToolTip("Thickness in px (draw stroke for new lines / eraser size)")
        self.air_draw_thickness_spin.valueChanged.connect(self._on_air_draw_thickness_changed)
        air_row.addWidget(self.air_draw_thickness_spin)
        clear_air_btn = QPushButton("Clear Drawing")
        clear_air_btn.clicked.connect(self._clear_air_drawing)
        air_row.addWidget(clear_air_btn)
        air_row.addStretch(1)
        toggles_lay.addLayout(air_row)

        hint = QLabel("Tip: only one tool can be on at a time. Toggle Air draw / erase on to use it.")
        hint.setWordWrap(True)
        toggles_lay.addWidget(hint)
        t.addWidget(toggles)
        t.addStretch(1)
        return tab

    def _og_build_soundboard_tab(self):
        tab = QWidget()
        t = QVBoxLayout(tab)
        t.setContentsMargins(8, 8, 8, 8)
        intro = QLabel("Click a sound to play it. Click rapidly to re-trigger — "
                       "each click starts a fresh playback.")
        intro.setWordWrap(True)
        intro.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        t.addWidget(intro)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        self.soundboard_host = QWidget()
        self.soundboard_grid = QGridLayout(self.soundboard_host)
        self.soundboard_grid.setAlignment(Qt.AlignmentFlag.AlignTop)
        # Keep long sound names from forcing the grid (and tab) wider than
        # the pane: clip/ellipsis instead of overflowing to the right.
        self.soundboard_host.setSizePolicy(
            QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        scroll.setWidget(self.soundboard_host)
        t.addWidget(scroll, 1)
        add_btn = QPushButton("Add Sound...")
        add_btn.clicked.connect(self._add_sound_dialog)
        t.addWidget(add_btn)
        stop_btn = QPushButton("Stop All Sounds")
        stop_btn.clicked.connect(_stop_all_sounds)
        t.addWidget(stop_btn)
        self._rebuild_soundboard()
        return tab

    def _og_build_sound_assign_tab(self):
        tab = QWidget()
        t = QVBoxLayout(tab)
        t.setContentsMargins(8, 8, 8, 8)
        intro = QLabel("Assign a sound to each effect. The sound plays when "
                       "the effect is turned on (via button or gesture).")
        intro.setWordWrap(True)
        intro.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        t.addWidget(intro)
        self.sound_assign_table = QTableWidget(0, 2)
        self.sound_assign_table.setHorizontalHeaderLabels(["Effect", "Sound"])
        # Stretch to the pane width (no right overflow); long names shrink
        # instead of widening the table.
        hdr = self.sound_assign_table.horizontalHeader()
        hdr.setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        hdr.setStretchLastSection(True)
        self.sound_assign_table.verticalHeader().setVisible(False)
        self.sound_assign_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        t.addWidget(self.sound_assign_table, 1)
        self._rebuild_effect_sound_rows()
        return tab

    def _og_build_settings_tab(self):
        tab = QWidget()
        t = QVBoxLayout(tab)
        t.setContentsMargins(8, 8, 8, 8)
        t.setSpacing(6)

        def section(title):
            frame = QFrame()
            lay = QVBoxLayout(frame)
            lay.setContentsMargins(10, 8, 10, 8)
            lay.setSpacing(6)
            lbl = QLabel(title)
            lbl.setStyleSheet("font-size: 13px; font-weight: 600; padding: 2px 0px;")
            lay.addWidget(lbl)
            t.addWidget(frame)
            return lay

        lay = section("Appearance")
        row = QHBoxLayout()
        row.addWidget(QLabel("Theme:"))
        self.theme_combo = QComboBox()
        self.theme_combo.addItems(list(THEMES.keys()))
        self.theme_combo.setCurrentText(str(self.settings.get("theme", "Monochrome")))
        row.addWidget(self.theme_combo, 1)
        lay.addLayout(row)
        self.custom_theme_box = QFrame()
        custom_lay = QVBoxLayout(self.custom_theme_box)
        custom_lay.setContentsMargins(10, 6, 10, 6)
        custom_lay.setSpacing(4)
        custom_lay.addWidget(QLabel("Custom colors"))
        self._custom_color_buttons = {}
        for key, label in (("bg", "Background"), ("surface", "Panel / Surface"),
                           ("text", "Text"), ("accent", "Accent / Selection"),
                           ("border", "Border")):
            crow = QHBoxLayout()
            crow.addWidget(QLabel(label + ":"))
            btn = QPushButton()
            btn.clicked.connect(lambda _c=False, k=key: self._pick_custom_theme_color(k))
            crow.addWidget(btn, 1)
            custom_lay.addLayout(crow)
            self._custom_color_buttons[key] = btn
        reset_row = QHBoxLayout()
        reset_btn = QPushButton("Reset custom colors")
        reset_btn.clicked.connect(self._reset_custom_theme_colors)
        reset_row.addWidget(reset_btn)
        reset_row.addStretch(1)
        custom_lay.addLayout(reset_row)
        lay.addWidget(self.custom_theme_box)
        self._sync_custom_theme_controls()

        lay = section("Camera / Output (applies on next Start)")
        row = QHBoxLayout()
        row.addWidget(QLabel("Resolution:"))
        self.res_combo = QComboBox()
        for label, wh in (("640×480", (640, 480)), ("1280×720", (1280, 720)),
                          ("800×600", (800, 600)), ("1024×768", (1024, 768)),
                          ("1920×1080", (1920, 1080))):
            self.res_combo.addItem(label, wh)
        cur_res = (int(self.settings["width"]), int(self.settings["height"]))
        idx = self.res_combo.findData(cur_res)
        if idx >= 0:
            self.res_combo.setCurrentIndex(idx)
        row.addWidget(self.res_combo, 1)
        lay.addLayout(row)
        row = QHBoxLayout()
        row.addWidget(QLabel("FPS:"))
        self.fps_spin = QSpinBox()
        self.fps_spin.setRange(1, 60)
        self.fps_spin.setValue(int(self.settings["fps"]))
        row.addWidget(self.fps_spin)
        row.addStretch(1)
        lay.addLayout(row)
        row = QHBoxLayout()
        row.addWidget(QLabel("Virtual camera:"))
        self.vcam_edit = QLineEdit(str(self.settings["vcam_device"]))
        row.addWidget(self.vcam_edit, 1)
        lay.addLayout(row)

        lay = section("Preview Selector")
        row = QHBoxLayout()
        row.addWidget(QLabel("Mode:"))
        self.selector_combo = QComboBox()
        self.selector_combo.addItem("Preview (composite)", "preview")
        self.selector_combo.addItem("Greenscreen preview", "greenscreen")
        cur_mode = str(self.settings.get("selector_mode", "preview"))
        sidx = self.selector_combo.findData(cur_mode)
        if sidx >= 0:
            self.selector_combo.setCurrentIndex(sidx)
        row.addWidget(self.selector_combo, 1)
        lay.addLayout(row)
        row = QHBoxLayout()
        row.addWidget(QLabel("Chroma similarity:"))
        self.chroma_slider = QSlider(Qt.Orientation.Horizontal)
        self.chroma_slider.setRange(5, 100)
        self.chroma_slider.setValue(int(round(float(self.settings.get("chroma_similarity", 0.35)) * 100)))
        row.addWidget(self.chroma_slider, 1)
        self.chroma_value_label = QLabel(f"{self.chroma_slider.value()}%")
        row.addWidget(self.chroma_value_label)
        lay.addLayout(row)
        row = QHBoxLayout()
        row.addWidget(QLabel("Chroma key:"))
        self.chroma_color_btn = QPushButton()
        self._update_chroma_color_btn()
        row.addWidget(self.chroma_color_btn)
        row.addStretch(1)
        lay.addLayout(row)
        note = QLabel("Greenscreen keying affects the preview only; the virtual "
                      "camera output stays clean.")
        note.setWordWrap(True)
        lay.addWidget(note)

        lay = section("Overlay Fade (auto-fade)")
        row = QHBoxLayout()
        row.addWidget(QLabel("Fade seconds:"))
        self.fade_spin_settings = QDoubleSpinBox()
        self.fade_spin_settings.setRange(0.0, 10.0)
        self.fade_spin_settings.setSingleStep(0.1)
        self.fade_spin_settings.setValue(float(self.settings.get("fade_seconds", 1.0)))
        row.addWidget(self.fade_spin_settings)
        row.addStretch(1)
        lay.addLayout(row)

        # wire signals after initial values are set
        self.theme_combo.currentTextChanged.connect(self._on_theme_changed)
        self.res_combo.currentIndexChanged.connect(self._on_resolution_changed)
        self.fps_spin.valueChanged.connect(self._on_fps_changed)
        self.vcam_edit.editingFinished.connect(self._on_vcam_changed)
        self.selector_combo.currentIndexChanged.connect(self._on_selector_changed)
        self.chroma_slider.valueChanged.connect(self._on_chroma_similarity_changed)
        self.chroma_color_btn.clicked.connect(self._pick_chroma_color)
        self.fade_spin_settings.valueChanged.connect(
            lambda v: self._set_fade(float(v), source="settings"))

        t.addStretch(1)
        return tab

    def _og_build_extensions_tab(self):
        tab = QWidget()
        row = QHBoxLayout(tab)
        row.setContentsMargins(8, 8, 8, 8)
        left = QVBoxLayout()
        for text, slot in (("Add Script", self._import_script),
                           ("Remove Script", self._remove_script),
                           ("Reload", self._reload_scripts)):
            btn = QPushButton(text)
            btn.clicked.connect(lambda _c=False, fn=slot: fn())
            left.addWidget(btn)
        self.effects_label = QLabel(f"Effects: {len(self.effect_names)} loaded")
        left.addWidget(self.effects_label)
        left.addStretch(1)
        row.addLayout(left, 1)
        self.script_list = QListWidget()
        row.addWidget(self.script_list, 2)
        self._refresh_script_list()
        return tab

    def _refresh_script_list(self):
        widget = getattr(self, "script_list", None)
        if not _widget_alive(widget):
            return
        widget.clear()
        added = self.settings.get("extensions", [])
        if not os.path.isdir(EFFECTS_DIR):
            return
        for name in sorted(os.listdir(EFFECTS_DIR)):
            if name.endswith(".py") and not name.startswith("_"):
                item = QListWidgetItem(name if name in added else f"{name}  (built-in)")
                item.setData(Qt.ItemDataRole.UserRole, name)
                widget.addItem(item)

    def _reload_scripts(self):
        try:
            self._refresh_effects_list()
        except Exception as exc:
            self._warn_popup("Reload failed", str(exc))
        self._refresh_script_list()

    def _remove_script(self):
        item = self.script_list.currentItem()
        if item is None:
            return
        name = item.data(Qt.ItemDataRole.UserRole)
        added = self.settings.get("extensions", [])
        if name not in added:
            self._warn_popup("Remove script", "Only scripts you added can be removed.")
            return
        if QMessageBox.question(self, "Remove script", f"Remove {name}?") != QMessageBox.StandardButton.Yes:
            return
        path = os.path.join(EFFECTS_DIR, name)
        try:
            os.replace(path, path + ".removed")  # kept on disk, no longer loaded
        except OSError as exc:
            self._warn_popup("Remove failed", str(exc))
            return
        added.remove(name)
        self._save_settings()
        self._reload_scripts()
        self._log(f"Removed {name}. Restart the app to unload it completely.")

    def _og_build_api_tab(self):
        tab = QWidget()
        t = QVBoxLayout(tab)
        t.setContentsMargins(8, 8, 8, 8)
        info = QLabel(
            f"HTTP API on http://127.0.0.1:{API_PORT}\n\n"
            "GET  /                    → health check\n"
            "GET  /viewer              → live preview page (OBS Browser Source)\n"
            "GET  /video.mjpg          → MJPEG video stream\n"
            "GET  /api/status          → running state, camera, active effects\n"
            "GET  /api/effects         → effect list with active states\n"
            "GET  /api/sounds          → loaded sounds\n"
            "GET  /api/gestures        → gesture bindings\n"
            "POST /api/effect/<name>   → toggle effect (?active=1/0 to set)\n"
            "POST /api/sound/<name>    → play a soundboard sound\n"
            "POST /api/sounds/stop     → stop all playing sounds")
        info.setStyleSheet("font-family: 'DejaVu Sans Mono', monospace;")
        info.setWordWrap(True)
        t.addWidget(QLabel("Status"))
        self.status_text = QTextEdit()
        self.status_text.setReadOnly(True)
        self.status_text.setMinimumHeight(180)
        t.addWidget(self.status_text, 1)
        t.addWidget(QLabel("API requests"))
        self.api_log = QTextEdit()
        self.api_log.setReadOnly(True)
        self.api_log.setMinimumHeight(140)
        t.addWidget(self.api_log, 1)
        t.addWidget(info)
        return tab

    def _og_make_preview_label(self):
        """Fixed-size black preview box for imported images/backgrounds.

        The box never changes size when an image is picked, so picking a
        picture cannot widen the panel or make the effects tab scroll
        sideways. The pixmap is scaled down to fit inside this fixed box.
        """
        label = QLabel()
        label.setFixedSize(280, 220)
        label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        label.setStyleSheet(
            "background-color: #0A090A; color: #838283; border: 1px solid #302E31; "
            "border-radius: 8px;")
        return label

    @staticmethod
    def _og_scaled_pixmap(img: np.ndarray, max_w: int = 276, max_h: int = 216) -> QPixmap:
        """BGR/uint8 numpy image -> QPixmap fitted inside the given box."""
        if img is None:
            return QPixmap()
        if img.ndim == 2:
            rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
        elif img.shape[2] == 4:
            rgb = cv2.cvtColor(img, cv2.COLOR_BGRA2RGB)
        else:
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        if h <= 0 or w <= 0:
            return QPixmap()
        scale = min(max_w / w, max_h / h, 1.0)
        if scale < 1.0:
            rgb = cv2.resize(rgb, (max(1, int(w * scale)), max(1, int(h * scale))),
                             interpolation=cv2.INTER_AREA)
        qimg = QImage(rgb.data, rgb.shape[1], rgb.shape[0],
                      rgb.shape[1] * 3, QImage.Format.Format_RGB888).copy()
        return QPixmap.fromImage(qimg)

    @staticmethod
    def _og_short_display_name(path, limit: int = 32) -> str:
        """Bounded filename for captions so a long name cannot widen the panel."""
        name = os.path.basename(path) if path else "selected image"
        if len(name) <= limit:
            return name
        return name[:limit - 3] + "..."

    def _og_refresh_image_previews(self):
        """Repaint the overlay, transform PNG and background previews."""
        def _show(label, caption, img, path, empty_text):
            if not _widget_alive(label) or not _widget_alive(caption):
                return
            if img is None:
                label.clear()
                caption.setText(empty_text)
                return
            label.setPixmap(self._og_scaled_pixmap(img, label.width() - 4, label.height() - 4))
            size = f"{img.shape[1]}x{img.shape[0]}"
            caption.setText(f"{self._og_short_display_name(path)} ({size})")

        _show(self.overlay_preview_label, self.overlay_caption,
              self._load_image_slot("face_overlay", "overlay_img"),
              self.overlay_path, "No overlay image selected")
        if hasattr(self, "full_preview_label"):
            _show(self.full_preview_label, self.full_caption,
                  self._load_image_slot("full_overlay", "overlay_img"),
                  self.overlay_path, "No overlay image selected")
        selected = self._get_selected_add_png_item()
        if selected is not None and selected.get("img") is not None:
            _show(self.transform_preview_label, self.transform_caption,
                  selected.get("img"), selected.get("path"), "No PNGs added")
            n = len(getattr(self, "add_png_items", []))
            if _widget_alive(self.transform_caption):
                self.transform_caption.setText(
                    f"Selected: {self._og_short_display_name(selected.get('path'))} "
                    f"({selected.get('img').shape[1]}x{selected.get('img').shape[0]})  |  {n} PNG(s)")
        elif _widget_alive(self.transform_preview_label) and _widget_alive(self.transform_caption):
            self.transform_preview_label.clear()
            self.transform_caption.setText("No PNGs added")
        self._refresh_add_png_list_ui()

    def _add_tab(self, widget, icon_name, label):
        # New mode borrows Classic's scrollable panes, but keeps the short
        # tabs and compact header. Nothing gets squeezed into a tiny row.
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setWidget(widget)
        idx = self.tabs.addTab(scroll, QIcon(), label)
        self.tabs.setTabToolTip(idx, label)

        # Filled icons by default (Phosphor fill). Fall back to older packs.
        base = Path(HERE) / "icons" / "phosphor"
        raw = QPixmap(str(base / f"{icon_name}.png"))
        if raw.isNull():
            base = Path(HERE) / "icons" / "lucide"
            raw = QPixmap(str(base / f"{icon_name}.png"))
        if raw.isNull():
            base = Path(HERE) / "icons" / "material"
            raw = QPixmap(str(base / f"{icon_name}-filled.png"))
        if raw.isNull():
            raw = QPixmap(str(base / f"{icon_name}.png"))

        light_pix = _tint_pixmap(raw, "#ACABAD", size=18)
        dark_pix = _tint_pixmap(raw, "#FFFFFF", size=18)
        self.tabs.tabBar().icon_cache[idx] = (light_pix, dark_pix)
        return idx

    def _build_ui(self):
        # Use the Classic (OG) UI only.
        self._og_build_ui()

    def _apply_ui_mode(self):
        # Classic-only UI: no-op.
        return

    # ---- tab 0: Effects / Studio ----
    def _build_effects_tab(self):
        tab = QWidget()
        t = QVBoxLayout(tab)
        t.setContentsMargins(8, 8, 8, 8)
        t.setSpacing(6)

        cam_box = QFrame()
        cam_lay = QVBoxLayout(cam_box)
        cam_lay.setContentsMargins(8, 8, 8, 8)
        cam_lay.setSpacing(5)
        cam_lay.addWidget(QLabel("Camera / Output"))
        cam_row = QHBoxLayout()
        cam_row.addWidget(QLabel("Input:"))
        self.cam_combo = QComboBox()
        for c in self.available_cameras:
            self.cam_combo.addItem(platform_layer.camera_label(c), c)
        if not self.available_cameras:
            self.cam_combo.addItem("(no cameras found)", -1)
        # pick saved camera if possible
        saved_cam = self.settings.get("camera_index")
        try:
            saved_cam = int(saved_cam) if saved_cam is not None else None
        except Exception:
            saved_cam = None
        if saved_cam is not None:
            idx = self.cam_combo.findData(saved_cam)
            if idx >= 0:
                self.cam_combo.setCurrentIndex(idx)
        cam_row.addWidget(self.cam_combo, 1)
        self.cam_combo.currentIndexChanged.connect(self._on_camera_changed)
        self.refresh_cam_btn = QPushButton("Refresh")
        self.refresh_cam_btn.setToolTip("Rescan cameras. Unplug and replug if it is being stubborn.")
        self.refresh_cam_btn.clicked.connect(self._refresh_cameras)
        cam_row.addWidget(self.refresh_cam_btn)
        cam_lay.addLayout(cam_row)
        row2 = QHBoxLayout()
        self.start_btn = QPushButton("Start")
        self.start_btn.setToolTip("Starts the camera. If this does nothing, the camera box is the first suspect.")
        self.start_btn.clicked.connect(self._start)
        self.stop_btn = QPushButton("Stop")
        self.stop_btn.setEnabled(False)
        self.stop_btn.setToolTip("Stops the camera. Also stops sounds, because leftover noise is rude.")
        self.stop_btn.clicked.connect(self._on_stop_clicked)
        row2.addWidget(self.start_btn)
        row2.addWidget(self.stop_btn)
        cam_lay.addLayout(row2)
        row3 = QHBoxLayout()
        self.shot_btn = QPushButton("Screenshot")
        self.shot_btn.setToolTip("Saves the current preview into screenshots/. Ctrl+S works too.")
        self.shot_btn.clicked.connect(self._save_screenshot)
        self.open_shots_btn = QPushButton("Shots")
        self.open_shots_btn.clicked.connect(self._open_screenshots_folder)
        self.flip_preview_btn = QPushButton("Flip: OFF")
        self.flip_preview_btn.setToolTip("Mirrors the preview only. Your virtual camera stays normal.")
        self.flip_preview_btn.setCheckable(True)
        self.flip_preview_btn.blockSignals(True)
        self.flip_preview_btn.setChecked(self._preview_mirrored)
        self.flip_preview_btn.setText(
            "Flip: " + ("ON" if self._preview_mirrored else "OFF"))
        self.flip_preview_btn.blockSignals(False)
        self.flip_preview_btn.toggled.connect(self._toggle_preview_flip)
        row3.addWidget(self.shot_btn)
        row3.addWidget(self.open_shots_btn)
        row3.addWidget(self.flip_preview_btn)
        cam_lay.addLayout(row3)
        t.addWidget(cam_box)

        qx = QFrame()
        qx_lay = QVBoxLayout(qx)
        qx_lay.setContentsMargins(8, 8, 8, 8)
        qx_lay.setSpacing(5)
        row = QHBoxLayout()
        row.addWidget(QLabel("Toggles:"))
        for i, name in enumerate(("goku_teleport", "face_pixelate", "glitch",
                                  "watchdog-Ayelinn(WIP)", "text_overlay")):
            btn = QPushButton(f"{self.TOGGLE_LABELS[name]}: OFF")
            btn.clicked.connect(lambda _c=False, n=name: self._toggle_effect(n))
            row.addWidget(btn)
            self._toggle_buttons[name] = btn
            if i == 1:
                qx_lay.addLayout(row)
                row = QHBoxLayout()
        qx_lay.addLayout(row)
        row2 = QHBoxLayout()
        row2.addWidget(QLabel("Pixel:"))
        self.pixel_size_combo = QComboBox()
        self.pixel_size_combo.addItems(["8", "16", "32", "64"])
        self.pixel_size_combo.setCurrentText("32")
        self.pixel_size_combo.currentTextChanged.connect(
            self._on_pixel_size_changed)
        row2.addWidget(self.pixel_size_combo)
        release_btn = QPushButton("Release All")
        release_btn.clicked.connect(self._release_all_effects)
        row2.addWidget(release_btn)
        qx_lay.addLayout(row2)
        t.addWidget(qx)

        ov = QFrame()
        ov_lay = QVBoxLayout(ov)
        ov_lay.setContentsMargins(8, 6, 8, 6)
        ov_lay.setSpacing(5)
        btn_row = QHBoxLayout()
        btn_row.addWidget(QLabel("Overlays:"))
        for name in ("face_overlay", "full_overlay"):
            btn = QPushButton(f"{self.TOGGLE_LABELS[name]}: OFF")
            btn.clicked.connect(lambda _c=False, n=name: self._toggle_effect(n))
            btn_row.addWidget(btn)
            self._toggle_buttons[name] = btn
        ov_lay.addLayout(btn_row)
        ov_row = QHBoxLayout()
        self.overlay_preview_label = self._make_preview_label()
        ov_row.addWidget(self.overlay_preview_label, 0, Qt.AlignmentFlag.AlignTop)
        ov_side = QVBoxLayout()
        pick_btn = QPushButton("Pick Overlay")
        pick_btn.clicked.connect(self._pick_overlay_image)
        ov_side.addWidget(pick_btn)
        self.overlay_caption = QLabel("No overlay")
        self.overlay_caption.setWordWrap(True)
        self.overlay_caption.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        ov_side.addWidget(self.overlay_caption)
        fade_row = QHBoxLayout()
        fade_row.addWidget(QLabel("Fade:"))
        self.fade_spin = QDoubleSpinBox()
        self.fade_spin.setRange(0.0, 10.0)
        self.fade_spin.setSingleStep(0.1)
        self.fade_spin.setValue(float(self.settings.get("fade_seconds", 1.0)))
        self.fade_spin.valueChanged.connect(self._on_fade_changed)
        fade_row.addWidget(self.fade_spin)
        fade_row.addStretch(1)
        ov_side.addLayout(fade_row)
        ov_row.addLayout(ov_side, 1)
        ov_lay.addLayout(ov_row)
        t.addWidget(ov)

        # Add PNG gets its own corner: multiple images, own size/anchor/fade.
        tx = QFrame()
        tx_lay = QVBoxLayout(tx)
        tx_lay.setContentsMargins(8, 6, 8, 6)
        tx_lay.setSpacing(5)
        top_row = QHBoxLayout()
        top_row.addWidget(QLabel("Transform PNG"))
        _tx_btn = QPushButton(f"{self.TOGGLE_LABELS['transform_png']}: OFF")
        _tx_btn.clicked.connect(
            lambda _c=False: self._toggle_effect("transform_png"))
        top_row.addWidget(_tx_btn)
        self._toggle_buttons["transform_png"] = _tx_btn
        transform_pick_btn = QPushButton("Pick Image")
        transform_pick_btn.clicked.connect(self._pick_transform_image)
        top_row.addWidget(transform_pick_btn)
        tx_lay.addLayout(top_row)

        tx_lay.addWidget(QLabel("PNGs (click a row to edit; drag on preview to reposition):"))
        self.add_png_list_container = QWidget()
        self.add_png_list_layout = QVBoxLayout(self.add_png_list_container)
        self.add_png_list_layout.setContentsMargins(0, 0, 0, 0)
        self.add_png_list_layout.setSpacing(4)
        tx_lay.addWidget(self.add_png_list_container)

        tx_row = QHBoxLayout()
        self.transform_preview_label = self._make_preview_label()
        tx_row.addWidget(self.transform_preview_label, 0, Qt.AlignmentFlag.AlignTop)
        tx_side = QVBoxLayout()
        tx_side.setSpacing(4)
        self.transform_caption = QLabel("No transform image")
        self.transform_caption.setWordWrap(True)
        self.transform_caption.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        tx_side.addWidget(self.transform_caption)

        size_row = QHBoxLayout()
        size_row.addWidget(QLabel("Size"))
        self.transform_size_slider = QSlider(Qt.Orientation.Horizontal)
        self.transform_size_slider.setRange(50, 300)
        self.transform_size_slider.setSingleStep(1)
        self.transform_size_slider.setPageStep(10)
        _pct = int(self.settings.get("transform_size_percent", 100))
        self.transform_size_slider.setValue(max(50, min(300, _pct)))
        size_row.addWidget(self.transform_size_slider, 1)
        self.transform_size_spin = QSpinBox()
        self.transform_size_spin.setRange(50, 300)
        self.transform_size_spin.setSuffix("%")
        self.transform_size_spin.setValue(max(50, min(300, _pct)))
        self.transform_size_spin.setFixedWidth(68)
        size_row.addWidget(self.transform_size_spin)
        tx_side.addLayout(size_row)
        self.transform_size_slider.valueChanged.connect(self._on_transform_size_changed)
        self.transform_size_spin.valueChanged.connect(self._on_transform_size_changed)

        anchor_row = QHBoxLayout()
        anchor_row.addWidget(QLabel("Anchor"))
        self.transform_anchor_combo = QComboBox()
        self.transform_anchor_combo.addItem("Auto", "auto")
        self.transform_anchor_combo.addItem("Bottom", "bottom")
        self.transform_anchor_combo.addItem("Middle", "middle")
        _amode = str(self.settings.get("transform_anchor_mode", "auto"))
        _idx = self.transform_anchor_combo.findData(_amode)
        if _idx >= 0:
            self.transform_anchor_combo.setCurrentIndex(_idx)
        self.transform_anchor_combo.currentIndexChanged.connect(
            self._on_transform_anchor_changed)
        anchor_row.addWidget(self.transform_anchor_combo, 1)
        self.transform_anchor_label = QLabel("no person")
        anchor_row.addWidget(self.transform_anchor_label, 1)
        tx_side.addLayout(anchor_row)

        offset_row = QHBoxLayout()
        offset_row.addWidget(QLabel("X"))
        self.transform_offset_x_spin = QSpinBox()
        self.transform_offset_x_spin.setRange(-4096, 4096)
        self.transform_offset_x_spin.setSingleStep(10)
        self.transform_offset_x_spin.setValue(int(
            self.settings.get("transform_offset_x", 0)))
        self.transform_offset_x_spin.setFixedWidth(68)
        offset_row.addWidget(self.transform_offset_x_spin)
        offset_row.addWidget(QLabel("Y"))
        self.transform_offset_y_spin = QSpinBox()
        self.transform_offset_y_spin.setRange(-4096, 4096)
        self.transform_offset_y_spin.setSingleStep(10)
        self.transform_offset_y_spin.setValue(int(
            self.settings.get("transform_offset_y", 0)))
        self.transform_offset_y_spin.setFixedWidth(68)
        offset_row.addWidget(self.transform_offset_y_spin)
        reset_btn = QPushButton("Reset")
        reset_btn.clicked.connect(self._on_transform_offset_reset)
        offset_row.addWidget(reset_btn)
        tx_side.addLayout(offset_row)

        fade_row2 = QHBoxLayout()
        fade_row2.addWidget(QLabel("Fade"))
        self.transform_fade_spin = QDoubleSpinBox()
        self.transform_fade_spin.setRange(0.0, 10.0)
        self.transform_fade_spin.setSingleStep(0.1)
        self.transform_fade_spin.setValue(float(
            self.settings.get("add_png_fade_seconds",
                              self.settings.get("transform_fade_seconds", 0.45))))
        self.transform_fade_spin.valueChanged.connect(self._on_transform_fade_changed)
        fade_row2.addWidget(self.transform_fade_spin)
        fade_row2.addStretch(1)
        tx_side.addLayout(fade_row2)
        self.transform_offset_x_spin.valueChanged.connect(
            self._on_transform_offset_changed)
        self.transform_offset_y_spin.valueChanged.connect(
            self._on_transform_offset_changed)
        tx_row.addLayout(tx_side, 1)
        tx_lay.addLayout(tx_row)
        t.addWidget(tx)
        t.addWidget(self._build_text_overlay_panel(compact=True))

        bottom = QVBoxLayout()

        bg = QFrame()
        bg_lay = QVBoxLayout(bg)
        bg_lay.setContentsMargins(8, 8, 8, 8)
        bg_lay.setSpacing(5)
        bg_top = QHBoxLayout()
        self.background_preview_label = self._make_preview_label()
        bg_top.addWidget(self.background_preview_label, 0, Qt.AlignmentFlag.AlignTop)
        bg_side = QVBoxLayout()
        bg_side.setSpacing(4)
        bg_side.addWidget(QLabel("Background"))
        self.bg_status_label = QLabel("Not captured")
        self.bg_status_label.setWordWrap(True)
        self.bg_status_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        bg_side.addWidget(self.bg_status_label)
        self.background_caption = QLabel("Background: not captured")
        self.background_caption.setWordWrap(True)
        self.background_caption.setSizePolicy(
            QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        bg_side.addWidget(self.background_caption)
        bg_top.addLayout(bg_side, 1)
        bg_lay.addLayout(bg_top)
        _disappear_btn = QPushButton(f"{self.TOGGLE_LABELS['disappear']}: OFF")
        _disappear_btn.setToolTip(
            "Manually hide/show yourself using the captured background. Independent of Add PNG.")
        _disappear_btn.clicked.connect(
            lambda _c=False: self._toggle_effect("disappear"))
        bg_lay.addWidget(_disappear_btn)
        self._toggle_buttons["disappear"] = _disappear_btn
        bg_btn = QPushButton("Recapture BG")
        bg_btn.setToolTip("step out of frame first pls")
        bg_btn.clicked.connect(self._request_bg_capture)
        bg_lay.addWidget(bg_btn)
        import_btn = QPushButton("Import Script")
        import_btn.clicked.connect(self._import_script)
        bg_lay.addWidget(import_btn)
        self.effects_label = QLabel(f"Effects: {len(self.effect_names)} loaded")
        self.effects_label.setWordWrap(True)
        self.effects_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        bg_lay.addWidget(self.effects_label)
        bottom.addWidget(bg, 0)

        log_box = QFrame()
        log_lay = QVBoxLayout(log_box)
        log_lay.setContentsMargins(8, 8, 8, 8)
        log_lay.setSpacing(5)
        log_head = QHBoxLayout()
        log_head.addWidget(QLabel("Status"))
        clear_status_btn = QPushButton("Clear")
        clear_status_btn.setToolTip("Wipe the status log. The camera keeps running.")
        log_head.addWidget(clear_status_btn)
        log_lay.addLayout(log_head)
        self.status_text = QTextEdit()
        self.status_text.setReadOnly(True)
        self.status_text.setMinimumHeight(56)
        self.status_text.setMaximumHeight(100)
        self.status_text.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        clear_status_btn.clicked.connect(self.status_text.clear)
        log_lay.addWidget(self.status_text, 1)
        bottom.addWidget(log_box, 0)
        t.addLayout(bottom, 0)
        return tab

    # ---- tab 1: Gestures ----
    def _build_gestures_tab(self):
        tab = QWidget()
        t = QVBoxLayout(tab)
        t.setContentsMargins(8, 8, 8, 8)
        toggles = QFrame()
        toggles_lay = QVBoxLayout(toggles)
        toggles_lay.setContentsMargins(6, 6, 6, 6)
        toggles_lay.addWidget(QLabel("Hand controls"))

        self.gestures_enabled_cb = QCheckBox("Enable hand gesture effects")
        self.gestures_enabled_cb.setChecked(bool(self.settings.get("gestures_enabled", True)))
        self.gestures_enabled_cb.toggled.connect(self._on_gestures_enabled_toggled)
        toggles_lay.addWidget(self.gestures_enabled_cb)

        self.air_draw_enabled_cb = QCheckBox("Enable air draw / erase")
        self.air_draw_enabled_cb.setChecked(bool(self.settings.get("air_draw_enabled", False)))
        self.air_draw_enabled_cb.toggled.connect(self._on_air_draw_enabled_toggled)
        toggles_lay.addWidget(self.air_draw_enabled_cb)

        air_mode_row = QHBoxLayout()
        air_mode_row.addWidget(QLabel("Tool:"))
        self.air_draw_draw_btn = QPushButton("Draw")
        self.air_draw_draw_btn.setCheckable(True)
        self.air_draw_draw_btn.setToolTip("Draw mode: pinch thumb+index")
        self.air_draw_erase_btn = QPushButton("Erase")
        self.air_draw_erase_btn.setCheckable(True)
        self.air_draw_erase_btn.setToolTip("Erase mode: closed fist")
        self.air_draw_auto_btn = QPushButton("Auto")
        self.air_draw_auto_btn.setCheckable(True)
        self.air_draw_auto_btn.setToolTip("Auto: pinch to draw, closed fist to erase")
        _am = str(self.settings.get("air_draw_mode", "draw"))
        self.air_draw_draw_btn.setChecked(_am == "draw")
        self.air_draw_erase_btn.setChecked(_am == "erase")
        self.air_draw_auto_btn.setChecked(_am == "auto")
        if _am not in ("draw", "erase", "auto"):
            self.air_draw_draw_btn.setChecked(True)
        self.air_draw_draw_btn.toggled.connect(self._on_air_draw_tool_toggled)
        self.air_draw_erase_btn.toggled.connect(self._on_air_draw_tool_toggled)
        self.air_draw_auto_btn.toggled.connect(self._on_air_draw_tool_toggled)
        air_mode_row.addWidget(self.air_draw_draw_btn)
        air_mode_row.addWidget(self.air_draw_erase_btn)
        air_mode_row.addWidget(self.air_draw_auto_btn)
        air_mode_row.addStretch(1)
        toggles_lay.addLayout(air_mode_row)

        air_row = QHBoxLayout()
        air_row.addWidget(QLabel("Stroke:"))
        self.air_draw_color_btn = QPushButton()
        self.air_draw_color_btn.setFixedWidth(28)
        self.air_draw_color_btn.setToolTip("Pick air draw stroke color (applies to new lines)")
        self._update_air_draw_color_btn()
        self.air_draw_color_btn.clicked.connect(self._on_air_draw_color_picked)
        air_row.addWidget(self.air_draw_color_btn)
        air_row.addWidget(QLabel("Thickness:"))
        self.air_draw_thickness_spin = QSpinBox()
        self.air_draw_thickness_spin.setRange(1, 80)
        self.air_draw_thickness_spin.setValue(max(1, int(self.settings.get("air_draw_thickness", 4))))
        self.air_draw_thickness_spin.setToolTip("Thickness in px (draw stroke for new lines / eraser size)")
        self.air_draw_thickness_spin.valueChanged.connect(self._on_air_draw_thickness_changed)
        air_row.addWidget(self.air_draw_thickness_spin)
        clear_air_btn = QPushButton("Clear Drawing")
        clear_air_btn.clicked.connect(self._clear_air_drawing)
        air_row.addWidget(clear_air_btn)
        air_row.addStretch(1)
        toggles_lay.addLayout(air_row)

        hint = QLabel("Tip: only one tool can be on at a time. Toggle Air draw / erase on to use it.")
        hint.setWordWrap(True)
        toggles_lay.addWidget(hint)
        t.addWidget(toggles)

        self.gesture_table = QTableWidget(0, 4)
        self.gesture_table.setHorizontalHeaderLabels(
            ["Gesture", "Mode", "Effect", "Active"])
        hdr = self.gesture_table.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        hdr.setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        self.gesture_table.setMinimumWidth(320)
        self.gesture_table.verticalHeader().setVisible(False)
        self.gesture_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        t.addWidget(self.gesture_table, 1)
        btn_row = QHBoxLayout()
        save_btn = QPushButton("Save Bindings")
        save_btn.clicked.connect(self._save_bindings)
        reset_btn = QPushButton("Reset to Defaults")
        reset_btn.clicked.connect(self._reset_bindings)
        btn_row.addWidget(save_btn)
        btn_row.addWidget(reset_btn)
        t.addLayout(btn_row)
        self._rebuild_gesture_rows()
        return tab

    def _rebuild_gesture_rows(self):
        if not hasattr(self, "gesture_table"):
            return
        self._gesture_status_items = {}
        table = self.gesture_table
        effect_values = ["(None)"] + list(self.effect_names)
        table.setRowCount(0)
        for g in self.gesture_list:
            row = table.rowCount()
            table.insertRow(row)
            binding = self.bindings.get(g, {})
            name_item = QTableWidgetItem(g)
            name_item.setToolTip(g)
            name_item.setTextAlignment(
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
            table.setItem(row, 0, name_item)

            mode_btns = []
            group = QButtonGroup(table)
            for mode in TRIGGER_MODES:
                mb = QPushButton(str(mode).capitalize())
                mb.setToolTip(f"{str(mode).capitalize()} trigger for {g}")
                group.addButton(mb)
                mode_btns.append(mb)
            switch = SegSwitch(mode_btns)
            current = binding.get("mode", "hold")
            for mode, mb in zip(TRIGGER_MODES, mode_btns):
                mb.setChecked(mode == current)
                mb.clicked.connect(
                    lambda _c=False, gg=g, m=mode: self._set_binding(gg, mode=m))
            table.setCellWidget(row, 3, switch)
            table.verticalHeader().setDefaultSectionSize(34)

            effect_cb = QComboBox()
            effect_cb.addItems(effect_values)
            effect_cb.setCurrentText(binding.get("efffect", "(None)"))
            effect_cb.setToolTip(f"Effect for {g}")
            effect_cb.currentTextChanged.connect(
                lambda txt, gg=g: self._set_binding(gg, effect=txt))
            table.setCellWidget(row, 1, effect_cb)

            status_item = QTableWidgetItem("○")
            status_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            status_item.setForeground(QColor("#999999"))
            table.setItem(row, 2, status_item)
            self._gesture_status_items[g] = status_item

    def _set_binding(self, gesture, effect=None, mode=None):
        b = self.bindings.setdefault(gesture, {})
        if effect is not None:
            b["effect"] = effect
            # Effect-level sound assignment lives in effect_sounds; sync
            # bindings so gesture rows stay consistent.
            self._set_effect_sound(effect, b.get("sound"))
        if mode is not None:
            b["mode"] = mode


    def _save_bindings(self):
        data = {
            "version": 1,
            "bindings": self.bindings,
            "gestures": self.gesture_list,
            "trigger_modes": list(TRIGGER_MODES),
        }
        try:
            save_bindings(data)
            self.bindings_data = data
            self._log("Bindings saved to gestures.json")
        except Exception as exc:
            self._warn_popup("Save failed", str(exc))

    def _reset_bindings(self):
        for g in self.gesture_list:
            self.bindings[g] = {"effect": "(None)", "mode": "hold", "sound": None}
        self._rebuild_gesture_rows()
        self._rebuild_effect_sound_rows()
        self._log("Bindings reset to defaults")

    # ---- tab 2: Soundboard ----
    def _build_soundboard_tab(self):
        tab = QWidget()
        t = QVBoxLayout(tab)
        t.setContentsMargins(8, 8, 8, 8)
        intro = QLabel("Click a sound to play it! add sounds to play")
        intro.setWordWrap(True)
        intro.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        t.addWidget(intro)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        self.soundboard_host = QWidget()
        self.soundboard_grid = QGridLayout(self.soundboard_host)
        self.soundboard_grid.setAlignment(Qt.AlignmentFlag.AlignTop)
        # Keep long sound names from forcing the grid (and tab) wider than
        # the pane: clip/ellipsis instead of overflowing to the right.
        self.soundboard_host.setSizePolicy(
            QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        scroll.setWidget(self.soundboard_host)
        t.addWidget(scroll, 1)
        add_btn = QPushButton("Add Sound...")
        add_btn.clicked.connect(self._add_sound_dialog)
        t.addWidget(add_btn)
        stop_btn = QPushButton("Stop All Sounds (shhh)")
        stop_btn.setToolTip("Kills every playing sound. Useful when everything talks at once.")
        stop_btn.clicked.connect(_stop_all_sounds)
        t.addWidget(stop_btn)
        self._rebuild_soundboard()
        return tab

    def _rebuild_soundboard(self):
        if not hasattr(self, "soundboard_grid"):
            return
        grid = self.soundboard_grid
        while grid.count():
            item = grid.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()
        if not self.sounds:
            grid.addWidget(QLabel("No sounds loaded yet — use “Add Sound...”."), 0, 0)
            return
        for i, name in enumerate(sorted(self.sounds.keys())):
            btn = QPushButton(name)
            btn.setToolTip(name)
            # No debounce/disabling: spam-clicks spawn overlapping playback.
            btn.clicked.connect(lambda _c=False, n=name: self._play_sound_by_name(n))
            grid.addWidget(btn, i // 3, i % 3)

    def _add_sound_dialog(self):
        path, _filt = QFileDialog.getOpenFileName(
            self, "Add sound",
            str(Path.home()),
            "Audio files (*.wav *.mp3 *.ogg *.flac *.m4a);;All files (*)")
        if path:
            self._add_sound_file(path)

    # ---- tab 3: Sound Assign ----
    def _build_sound_assign_tab(self):
        tab = QWidget()
        t = QVBoxLayout(tab)
        t.setContentsMargins(8, 8, 8, 8)
        intro = QLabel("Assign a sound to each effect. The sound plays when "
                       "the effect is turned on (via button or gesture).")
        intro.setWordWrap(True)
        intro.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        t.addWidget(intro)
        self.sound_assign_table = QTableWidget(0, 2)
        self.sound_assign_table.setHorizontalHeaderLabels(["Effect", "Sound"])
        # Stretch to the pane width (no right overflow); long names shrink
        # instead of widening the table.
        hdr = self.sound_assign_table.horizontalHeader()
        hdr.setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        hdr.setStretchLastSection(True)
        self.sound_assign_table.verticalHeader().setVisible(False)
        self.sound_assign_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        t.addWidget(self.sound_assign_table, 1)
        self._rebuild_effect_sound_rows()
        return tab

    def _rebuild_effect_sound_rows(self):
        if not hasattr(self, "sound_assign_table"):
            return
        table = self.sound_assign_table
        sound_values = ["(None)"] + sorted(self.sounds.keys())
        table.setRowCount(0)
        for eff_name in self.effect_names:
            row = table.rowCount()
            table.insertRow(row)
            effect_item = QTableWidgetItem(eff_name)
            effect_item.setToolTip(eff_name)
            table.setItem(row, 0, effect_item)
            sound_cb = QComboBox()
            sound_cb.addItems(sound_values)
            current = self.effect_sounds.get(eff_name, None)
            sound_cb.setCurrentText(current if current in sound_values else "(None)")
            sound_cb.currentTextChanged.connect(
                lambda txt, en=eff_name: self._set_effect_sound(en, None if txt == "(None)" else txt))
            table.setCellWidget(row, 1, sound_cb)

    def _set_effect_sound(self, effect_name, sound_name):
        self.effect_sounds[effect_name] = sound_name
        self._rebuild_effect_sound_rows()
        # keep gesture bindings that reference this effect in sync
        for g, b in self.bindings.items():
            if b.get("effect") == effect_name:
                b["sound"] = sound_name
        self._log(f"Effect '{effect_name}' sound set to: {sound_name}")

    # ---- tab 4: Settings ----
    def _build_settings_tab(self):
        tab = QWidget()
        t = QVBoxLayout(tab)
        t.setContentsMargins(8, 8, 8, 8)
        t.setSpacing(6)

        def section(title):
            frame = QFrame()
            lay = QVBoxLayout(frame)
            lay.setContentsMargins(10, 8, 10, 8)
            lay.setSpacing(6)
            lbl = QLabel(title)
            lbl.setStyleSheet("font-size: 13px; font-weight: 600; padding: 2px 0px;")
            lay.addWidget(lbl)
            t.addWidget(frame)
            return lay

        lay = section("Appearance")
        row = QHBoxLayout()
        row.addWidget(QLabel("Theme:"))
        self.theme_combo = QComboBox()
        self.theme_combo.addItems(list(THEMES.keys()))
        self.theme_combo.setCurrentText(str(self.settings.get("theme", "Monochrome")))
        row.addWidget(self.theme_combo, 1)
        lay.addLayout(row)
        self.custom_theme_box = QFrame()
        custom_lay = QVBoxLayout(self.custom_theme_box)
        custom_lay.setContentsMargins(10, 6, 10, 6)
        custom_lay.setSpacing(4)
        custom_lay.addWidget(QLabel("Custom colors"))
        self._custom_color_buttons = {}
        for key, label in (("bg", "Background"), ("surface", "Panel / Surface"),
                           ("text", "Text"), ("accent", "Accent / Selection"),
                           ("border", "Border")):
            crow = QHBoxLayout()
            crow.addWidget(QLabel(label + ":"))
            btn = QPushButton()
            btn.clicked.connect(lambda _c=False, k=key: self._pick_custom_theme_color(k))
            crow.addWidget(btn, 1)
            custom_lay.addLayout(crow)
            self._custom_color_buttons[key] = btn
        reset_row = QHBoxLayout()
        reset_btn = QPushButton("Reset custom colors")
        reset_btn.clicked.connect(self._reset_custom_theme_colors)
        reset_row.addWidget(reset_btn)
        reset_row.addStretch(1)
        custom_lay.addLayout(reset_row)
        lay.addWidget(self.custom_theme_box)
        self._sync_custom_theme_controls()


        lay = section("Camera / Output (applies on next Start)")
        row = QHBoxLayout()
        row.addWidget(QLabel("Resolution:"))
        self.res_combo = QComboBox()
        for label, wh in (("640×480", (640, 480)), ("1280×720", (1280, 720)),
                          ("800×600", (800, 600)), ("1024×768", (1024, 768)),
                          ("1920×1080", (1920, 1080))):
            self.res_combo.addItem(label, wh)
        cur_res = (int(self.settings["width"]), int(self.settings["height"]))
        idx = self.res_combo.findData(cur_res)
        if idx >= 0:
            self.res_combo.setCurrentIndex(idx)
        row.addWidget(self.res_combo, 1)
        lay.addLayout(row)
        row = QHBoxLayout()
        row.addWidget(QLabel("FPS:"))
        self.fps_spin = QSpinBox()
        self.fps_spin.setRange(1, 60)
        self.fps_spin.setValue(int(self.settings["fps"]))
        row.addWidget(self.fps_spin)
        row.addStretch(1)
        lay.addLayout(row)
        row = QHBoxLayout()
        row.addWidget(QLabel("Virtual camera:"))
        self.vcam_edit = QLineEdit(str(self.settings["vcam_device"]))
        row.addWidget(self.vcam_edit, 1)
        lay.addLayout(row)

        lay = section("Preview Selector")
        row = QHBoxLayout()
        row.addWidget(QLabel("Mode:"))
        self.selector_combo = QComboBox()
        self.selector_combo.addItem("Preview (composite)", "preview")
        self.selector_combo.addItem("Greenscreen preview", "greenscreen")
        cur_mode = str(self.settings.get("selector_mode", "preview"))
        sidx = self.selector_combo.findData(cur_mode)
        if sidx >= 0:
            self.selector_combo.setCurrentIndex(sidx)
        row.addWidget(self.selector_combo, 1)
        lay.addLayout(row)
        row = QHBoxLayout()
        row.addWidget(QLabel("Chroma similarity:"))
        self.chroma_slider = QSlider(Qt.Orientation.Horizontal)
        self.chroma_slider.setRange(5, 100)
        self.chroma_slider.setValue(int(round(float(self.settings.get("chroma_similarity", 0.35)) * 100)))
        row.addWidget(self.chroma_slider, 1)
        self.chroma_value_label = QLabel(f"{self.chroma_slider.value()}%")
        row.addWidget(self.chroma_value_label)
        lay.addLayout(row)
        row = QHBoxLayout()
        row.addWidget(QLabel("Chroma key:"))
        self.chroma_color_btn = QPushButton()
        self._update_chroma_color_btn()
        row.addWidget(self.chroma_color_btn)
        row.addStretch(1)
        lay.addLayout(row)
        note = QLabel("Greenscreen keying affects the preview only; the virtual "
                      "camera output stays clean.")
        note.setWordWrap(True)
        lay.addWidget(note)

        lay = section("Overlay Fade (auto-fade)")
        row = QHBoxLayout()
        row.addWidget(QLabel("Fade seconds:"))
        self.fade_spin_settings = QDoubleSpinBox()
        self.fade_spin_settings.setRange(0.0, 10.0)
        self.fade_spin_settings.setSingleStep(0.1)
        self.fade_spin_settings.setValue(float(self.settings.get("fade_seconds", 1.0)))
        row.addWidget(self.fade_spin_settings)
        row.addStretch(1)
        lay.addLayout(row)

        # wire signals after initial values are set
        self.theme_combo.currentTextChanged.connect(self._on_theme_changed)

        self.res_combo.currentIndexChanged.connect(self._on_resolution_changed)
        self.fps_spin.valueChanged.connect(self._on_fps_changed)
        self.vcam_edit.editingFinished.connect(self._on_vcam_changed)
        self.selector_combo.currentIndexChanged.connect(self._on_selector_changed)
        self.chroma_slider.valueChanged.connect(self._on_chroma_similarity_changed)
        self.chroma_color_btn.clicked.connect(self._pick_chroma_color)
        self.fade_spin_settings.valueChanged.connect(
            lambda v: self._set_fade(float(v), source="settings"))

        t.addStretch(1)
        return tab

    def _update_chroma_color_btn(self):
        rgb = self.settings.get("chroma_key_rgb", [0, 255, 0])
        hexcol = "#{:02x}{:02x}{:02x}".format(*[int(c) for c in rgb])
        self.chroma_color_btn.setText(f"Key color: {hexcol}")
        self.chroma_color_btn.setStyleSheet(
            f"background-color: {hexcol}; color: #000; border: 1px solid #888;")

    def _sync_custom_theme_controls(self):
        box = getattr(self, "custom_theme_box", None)
        if box is not None:
            box.setVisible(str(self.settings.get("theme", "Monochrome")) == "Custom")
        colors = self._custom_theme_colors()
        for key, btn in getattr(self, "_custom_color_buttons", {}).items():
            if btn is None:
                continue
            col = colors.get(key, DEFAULT_CUSTOM_COLORS.get(key, "#ffffff"))
            btn.setText(col)
            text_col = _contrast_text(col)
            btn.setStyleSheet(f"background-color: {col}; color: {text_col}; border: 1px solid #888; padding: 4px 8px;")

    def _pick_custom_theme_color(self, key):
        colors = self._custom_theme_colors()
        cur = QColor(colors.get(key, DEFAULT_CUSTOM_COLORS.get(key, "#ffffff")))
        chosen = QColorDialog.getColor(cur, self, f"Pick {key} color")
        if not chosen.isValid():
            return
        colors[key] = chosen.name()
        self.settings["custom_theme"] = colors
        self._save_settings()
        if str(self.settings.get("theme")) != "Custom":
            self.settings["theme"] = "Custom"
            if hasattr(self, "theme_combo"):
                idx = self.theme_combo.findText("Custom")
                if idx >= 0:
                    self.theme_combo.blockSignals(True)
                    self.theme_combo.setCurrentIndex(idx)
                    self.theme_combo.blockSignals(False)
        self._apply_theme("Custom")
        self._log(f"Custom theme {key} set to {chosen.name()}")

    def _reset_custom_theme_colors(self):
        self.settings["custom_theme"] = dict(DEFAULT_CUSTOM_COLORS)
        self._save_settings()
        self._apply_theme(str(self.settings.get("theme", "Monochrome")))
        self._log("Custom theme colors reset")

    def _on_theme_changed(self, name):
        self.settings["theme"] = name
        self._save_settings()
        self._apply_theme(name)
        self._log(f"Theme switched to {name}")

    def _on_resolution_changed(self, _idx):
        wh = self.res_combo.currentData()
        if wh:
            self.settings["width"], self.settings["height"] = int(wh[0]), int(wh[1])
            self._save_settings()
            self._log(f"Resolution set to {wh[0]}x{wh[1]} (applies on next Start)")

    def _on_fps_changed(self, value):
        self.settings["fps"] = int(value)
        self._save_settings()

    def _on_vcam_changed(self):
        self.settings["vcam_device"] = self.vcam_edit.text().strip() or platform_layer.default_vcam_device()
        self._save_settings()

    def _on_selector_changed(self, _idx):
        mode = self.selector_combo.currentData()
        self.settings["selector_mode"] = mode
        self.state["selector_mode"] = mode
        self._save_settings()
        self._log(f"Preview selector: {mode}")

    def _on_chroma_similarity_changed(self, value):
        sim = value / 100.0
        self.settings["chroma_similarity"] = sim
        self.state["chroma_similarity"] = sim
        self.chroma_value_label.setText(f"{value}%")
        self._save_settings()

    def _air_draw_erase_at(self, st, pt, radius):
        air_draw.erase_at(st, pt, radius)

    def _update_air_draw(self, st, hands, frame_shape):
        air_draw.update(st, hands, frame_shape)

    def _render_air_draw(self, frame, st):
        air_draw.render(frame, st)

    def _on_gestures_enabled_toggled(self, checked):
        enabled = bool(checked)
        self.settings["gestures_enabled"] = enabled
        self.state["gestures_enabled"] = enabled
        if not enabled:
            self.state["last_detected_gesture"] = None
            self.state["gesture_status"] = "Hand: gestures disabled"
            for _g, s in self.state.get("gesture_state", {}).items():
                s["pressed"] = False
                s["just_pressed"] = False
                s["release_start"] = None
                s["hold_start"] = None
            for g in list(self.state.get("effect_toggles", {}).keys()):
                self.state["effect_toggles"][g] = False
        self._save_settings()

    def _on_air_draw_enabled_toggled(self, checked):
        enabled = bool(checked)
        self.settings["air_draw_enabled"] = enabled
        self.state["air_draw_enabled"] = enabled
        if not enabled:
            cur = self.state.get("air_draw_current")
            if isinstance(cur, dict) and len(cur.get("points") or []) >= 2:
                self.state.setdefault("air_draw_strokes", []).append(cur)
            self.state["air_draw_current"] = None
            self.state["air_draw_pinching"] = False
            self.state["air_draw_erasing"] = False
            self.state["air_draw_last"] = None
        self._save_settings()
        self._log(f"Air draw/erase: {'ON' if enabled else 'OFF'} (mode={self.state.get('air_draw_mode','draw')})")

    def _clear_air_drawing(self):
        self.state["air_draw_strokes"] = []
        self.state["air_draw_current"] = None
        self.state["air_draw_pinching"] = False
        self.state["air_draw_erasing"] = False
        self.state["air_draw_last"] = None

    def _update_air_draw_color_btn(self):
        rgb = self.settings.get("air_draw_color", (255, 255, 255))
        try:
            r, g, b = [int(x) for x in rgb]
        except Exception:
            r, g, b = 255, 255, 255
        if hasattr(self, "air_draw_color_btn"):
            self.air_draw_color_btn.setStyleSheet(
                f"background-color: rgb({r},{g},{b}); border: 1px solid #666; border-radius: 3px;")

    def _on_air_draw_color_picked(self):
        rgb = self.settings.get("air_draw_color", (255, 255, 255))
        try:
            r, g, b = [int(x) for x in rgb]
        except Exception:
            r, g, b = 255, 255, 255
        color = QColorDialog.getColor(QColor(r, g, b), self, "Pick air draw color")
        if not color.isValid():
            return
        new_rgb = (color.red(), color.green(), color.blue())
        self.settings["air_draw_color"] = list(new_rgb)
        self.state["air_draw_color"] = new_rgb
        self._update_air_draw_color_btn()
        self._save_settings()

    def _on_air_draw_thickness_changed(self, value):
        v = max(1, int(value))
        self.settings["air_draw_thickness"] = v
        self.state["air_draw_thickness"] = v
        self._save_settings()

    def _on_air_draw_tool_toggled(self, checked):
        btn = self.sender()
        if not isinstance(btn, QPushButton):
            return
        if not checked:
            return
        if btn is self.air_draw_erase_btn:
            mode = "erase"
        elif btn is self.air_draw_draw_btn:
            mode = "draw"
        elif hasattr(self, "air_draw_auto_btn") and btn is self.air_draw_auto_btn:
            mode = "auto"
        else:
            return

        for name in ("air_draw_draw_btn", "air_draw_erase_btn", "air_draw_auto_btn"):
            b = getattr(self, name, None)
            if isinstance(b, QPushButton):
                b.blockSignals(True)
                b.setChecked(False)
                b.blockSignals(False)
        btn.blockSignals(True)
        btn.setChecked(True)
        btn.blockSignals(False)

        # selecting a tool also enables air draw
        self.settings["air_draw_mode"] = mode
        self.state["air_draw_mode"] = mode
        self.settings["air_draw_enabled"] = True
        self.state["air_draw_enabled"] = True
        if hasattr(self, "air_draw_enabled_cb"):
            self.air_draw_enabled_cb.blockSignals(True)
            self.air_draw_enabled_cb.setChecked(True)
            self.air_draw_enabled_cb.blockSignals(False)

        cur = self.state.get("air_draw_current")
        if isinstance(cur, dict) and len(cur.get("points") or []) >= 2:
            self.state.setdefault("air_draw_strokes", []).append(cur)
        self.state["air_draw_current"] = None
        self.state["air_draw_pinching"] = False
        self.state["air_draw_erasing"] = False
        self._save_settings()
        self._log(f"Air draw tool: {mode.upper()} (enabled)")

    def _pick_chroma_color(self):
        rgb = self.settings.get("chroma_key_rgb", [0, 255, 0])
        initial = QColor(int(rgb[0]), int(rgb[1]), int(rgb[2]))
        color = QColorDialog.getColor(initial, self, "Pick chroma key color")
        if color.isValid():
            new_rgb = [color.red(), color.green(), color.blue()]
            self.settings["chroma_key_rgb"] = new_rgb
            self.state["chroma_key_rgb"] = tuple(new_rgb)
            self._save_settings()
            self._update_chroma_color_btn()
            self._log(f"Chroma key color set to #{color.name()[1:]}")

    # ---- tab 5: Scene Presets ----
    def _build_presets_tab(self):
        tab = QWidget()
        t = QVBoxLayout(tab)
        t.setContentsMargins(8, 8, 8, 8)
        t.setSpacing(6)

        intro = QLabel(
            "Save a whole scene setup (settings, gesture bindings, sounds, "
            "effect sounds, and image paths) and load it later with one click.")
        intro.setWordWrap(True)
        intro.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        t.addWidget(intro)

        name_row = QHBoxLayout()
        name_row.addWidget(QLabel("Preset name:"))
        self.preset_name_edit = QLineEdit()
        self.preset_name_edit.setPlaceholderText("e.g. Stream Setup")
        self.preset_name_edit.setToolTip("Give this setup a name. Blank names get a timestamp, because naming is hard.")
        name_row.addWidget(self.preset_name_edit, 1)
        t.addLayout(name_row)

        btn_row = QHBoxLayout()
        save_btn = QPushButton("Save Preset")
        save_btn.setToolTip("Saves settings, bindings, sounds and effect sounds to presets.json.")
        save_btn.clicked.connect(self._save_preset)
        load_btn = QPushButton("Load")
        load_btn.setToolTip("Loads the selected preset. Stop the camera first, it gets grumpy otherwise.")
        load_btn.clicked.connect(self._load_preset)
        delete_btn = QPushButton("Delete")
        delete_btn.clicked.connect(self._delete_preset)
        refresh_btn = QPushButton("Refresh")
        refresh_btn.clicked.connect(self._refresh_preset_list)
        for btn in (save_btn, load_btn, delete_btn, refresh_btn):
            btn_row.addWidget(btn)
        t.addLayout(btn_row)

        io_row = QHBoxLayout()
        import_btn = QPushButton("Import")
        import_btn.setToolTip("Bring presets in from a JSON file.")
        import_btn.clicked.connect(self._import_presets)
        export_btn = QPushButton("Export")
        export_btn.setToolTip("Copy all presets out to a JSON file.")
        export_btn.clicked.connect(self._export_presets)
        io_row.addWidget(import_btn)
        io_row.addWidget(export_btn)
        io_row.addStretch(1)
        t.addLayout(io_row)

        t.addWidget(QLabel("Saved presets:"))
        self.preset_list = QListWidget()
        self.preset_list.itemDoubleClicked.connect(lambda *_: self._load_preset())
        t.addWidget(self.preset_list, 1)
        self.preset_info_label = QLabel("")
        self.preset_info_label.setWordWrap(True)
        t.addWidget(self.preset_info_label)

        note = QLabel("Presets are stored in presets.json. Loading replaces "
                      "the current setup, so stop the camera first.")
        note.setWordWrap(True)
        t.addWidget(note)
        self._refresh_preset_list()
        return tab

    # ---- presets: storage ----
    def _read_presets(self):
        try:
            with open(PRESETS_FILE, "r", encoding="utf-8") as f:
                raw = json.load(f)
            presets = raw.get("presets", raw) if isinstance(raw, dict) else {}
            return presets if isinstance(presets, dict) else {}
        except FileNotFoundError:
            return {}
        except Exception as exc:
            self._log(f"Could not read presets.json: {exc}")
            return {}

    def _write_presets(self, presets):
        tmp = PRESETS_FILE + ".tmp"
        try:
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump({"version": 1, "presets": presets}, f, indent=2)
            os.replace(tmp, PRESETS_FILE)
            return True
        except Exception as exc:
            try:
                if os.path.exists(tmp):
                    os.remove(tmp)
            except Exception:
                pass
            self._warn_popup("Preset save failed", str(exc))
            return False

    def _import_presets(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Import presets", str(Path.home()),
            "Preset JSON (*.json);;All files (*)")
        if not path:
            return
        try:
            with open(path, "r", encoding="utf-8") as f:
                raw = json.load(f)
            if isinstance(raw, dict) and isinstance(raw.get("presets"), dict):
                incoming = raw["presets"]
            elif isinstance(raw, dict):
                incoming = {Path(path).stem: raw}
            else:
                incoming = {}
            if not incoming:
                self._info_popup("Nothing to import", "That file had no presets I could find.")
                return
            presets = self._read_presets()
            clashes = [name for name in incoming if name in presets]
            if clashes and not self._ask_popup(
                    "Import presets?",
                    f"This will overwrite {len(clashes)} existing preset(s). Continue?"):
                return
            presets.update(incoming)
            if self._write_presets(presets):
                first = next(iter(incoming))
                self._refresh_preset_list(select=first)
                self._log(f"Imported {len(incoming)} preset(s) from {os.path.basename(path)}")
        except Exception as exc:
            self._warn_popup("Import failed", str(exc))
            self._log(f"Preset import failed: {exc}")

    def _export_presets(self):
        presets = self._read_presets()
        if not presets:
            self._info_popup("No presets", "Save a preset first, then export them.")
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Export presets", "presets-export.json",
            "Preset JSON (*.json);;All files (*)")
        if not path:
            return
        path = str(path)
        if not path.lower().endswith(".json"):
            path += ".json"
        try:
            with open(path, "w", encoding="utf-8") as f:
                json.dump({"version": 1, "presets": presets}, f, indent=2)
            self._log(f"Exported {len(presets)} preset(s) to {os.path.basename(path)}")
        except Exception as exc:
            self._warn_popup("Export failed", str(exc))
            self._log(f"Preset export failed: {exc}")

    def _refresh_preset_list(self, select=None):
        presets = self._read_presets()
        current = select
        if current is None and hasattr(self, "preset_list"):
            item = self.preset_list.currentItem()
            current = item.text() if item is not None else None
        if hasattr(self, "preset_list"):
            self.preset_list.clear()
            for name in sorted(presets):
                item = QListWidgetItem(str(name))
                item.setData(Qt.ItemDataRole.UserRole, str(name))
                self.preset_list.addItem(item)
            if current:
                found = self.preset_list.findItems(str(current), Qt.MatchFlag.MatchExactly)
                if found:
                    self.preset_list.setCurrentItem(found[0])
        if hasattr(self, "preset_info_label"):
            self.preset_info_label.setText(f"{len(presets)} preset(s) saved in presets.json")

    def _selected_preset_name(self):
        item = self.preset_list.currentItem() if hasattr(self, "preset_list") else None
        if item is not None:
            name = item.data(Qt.ItemDataRole.UserRole) or item.text()
            if name:
                return str(name)
        edit = getattr(self, "preset_name_edit", None)
        return edit.text().strip() if edit is not None else None

    def _collect_preset_payload(self):
        settings = copy.deepcopy(self.settings)
        settings.pop("window_geometry", None)
        return {
            "version": 1,
            "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "settings": settings,
            "bindings": copy.deepcopy(self.bindings),
            "gestures": list(self.gesture_list),
            "sounds": copy.deepcopy(self.sounds),
            "effect_sounds": copy.deepcopy(self.effect_sounds),
            "overlay_path": self.overlay_path,
            "transform_path": self.transform_path,
        }

    def _save_preset(self):
        name = self.preset_name_edit.text().strip()
        if not name:
            name = time.strftime("Preset %Y-%m-%d %H-%M-%S")
        presets = self._read_presets()
        if name in presets:
            if not self._ask_popup("Overwrite preset?", f"Preset '{name}' already exists. Overwrite it?"):
                return
        presets[name] = self._collect_preset_payload()
        if self._write_presets(presets):
            self.preset_name_edit.setText(name)
            self._refresh_preset_list(select=name)
            self._log(f"Preset saved: {name}")

    def _delete_preset(self):
        name = self._selected_preset_name()
        if not name:
            self._info_popup("No preset selected", "Pick a preset from the list first.")
            return
        presets = self._read_presets()
        if name not in presets:
            self._warn_popup("Preset not found", f"No preset named '{name}'.")
            self._refresh_presets_list()
            return
        if not self._ask_popup("Delete preset?", f"Delete preset '{name}'?"):
            return
        del presets[name]
        if self._write_presets(presets):
            self._refresh_presets_list()
            self._log(f"Preset deleted: {name}")

    def _load_preset(self):
        if self._running:
            self._info_popup("Stop camera first", "Stop the camera before loading a preset. (safety thing)")
            return
        name = self._selected_preset_name()
        if not name:
            self._info_popup("No preset selected", "Pick a preset from the list first.")
            return
        presets = self._read_presets()
        payload = presets.get(name)
        if not isinstance(payload, dict):
            self._warn_popup("Preset not found", f"No preset named '{name}'.")
            self._refresh_presets_list()
            return
        if not self._ask_popup("Load preset?", f"Load '{name}'? This replaces the current settings, bindings and sounds."):
            return
        self._apply_preset_payload(payload)
        self.preset_name_edit.setText(name)
        self._log(f"Preset loaded: {name}")

    # ---- presets: apply ----
    def _apply_preset_payload(self, payload):
        try:
            current_geometry = self.settings.get("window_geometry")
            base = _load_settings()
            saved_settings = payload.get("settings", {})
            if isinstance(saved_settings, dict):
                base.update(copy.deepcopy(saved_settings))
            base["window_geometry"] = current_geometry
            self.settings = base

            self.gesture_list = list(payload.get("gestures") or self.gesture_list)
            self.bindings = copy.deepcopy(payload.get("bindings") or self.bindings)
            self.sounds = copy.deepcopy(payload.get("sounds") or self.sounds)
            self.effect_sounds = copy.deepcopy(payload.get("effect_sounds") or self.effect_sounds)
            self.sounds = {str(k): str(v) for k, v in self.sounds.items()
                           if isinstance(v, str)}

            for g in self.gesture_list:
                b = self.bindings.setdefault(g, {})
                b.setdefault("effect", "(None)")
                b.setdefault("mode", "hold")
                b.setdefault("sound", None)
            for b in self.bindings.values():
                if b.get("sound") not in self.sounds:
                    b["sound"] = None
            for name in self.effect_names:
                self.effect_sounds.setdefault(name, None)
            for name in list(self.effect_sounds):
                if self.effect_sounds[name] not in self.sounds:
                    self.effect_sounds[name] = None

            self.state["bindings"] = self.bindings
            self.state["gesture_list"] = self.gesture_list
            self.state["effect_sounds"] = self.effect_sounds
            self.state["gesture_state"] = {
                g: {"pressed": False, "just_pressed": False,
                    "press_start": None, "release_start": None}
                for g in self.gesture_list
            }
            self.state["effect_toggles"] = {g: False for g in self.gesture_list}
            self.state["gesture_gates"] = {
                g: _Gate() for g in ("two_hands_chest", "joined_palms", "fingers_forehead")
            }
            self.forced_effects.clear()
            for key in ("camera_index", "width", "height", "fps", "vcam_device",
                        "selector_mode", "chroma_similarity", "chroma_key_rgb"):
                if key in self.settings:
                    self.state[key] = copy.deepcopy(self.settings[key])
            self.state["chroma_key_rgb"] = tuple(
                self.settings.get("chroma_key_rgb", [0, 255, 0]))
            self._preview_mirrored = bool(self.settings.get("preview_mirrored", False))

            self._apply_theme(str(self.settings.get("theme", "Monochrome")))
            self._restore_add_pngs_from_settings()
            self._restore_text_overlay_from_settings()

            overlay_path = payload.get("overlay_path")
            if overlay_path and os.path.exists(overlay_path):
                self._set_overlay_image(overlay_path, source=" (preset)")
            else:
                self.overlay_path = None
                if overlay_path:
                    self._log(f"Preset image missing: {overlay_path}")
            # Legacy preset with a single transform image and no add_pngs list.
            legacy_tx = payload.get("transform_path")
            if legacy_tx and not self.settings.get("add_pngs"):
                if os.path.exists(legacy_tx):
                    self._set_transform_image(legacy_tx, source=" (preset)")
                else:
                    self._log(f"Preset image missing: {legacy_tx}")
            else:
                self.transform_path = None
            self._refresh_image_previews()

            self._save_settings()
            bindings_data = {
                "version": 1,
                "bindings": self.bindings,
                "gestures": self.gesture_list,
                "trigger_modes": list(TRIGGER_MODES),
            }
            save_bindings(bindings_data)
            self.bindings_data = bindings_data
            self._save_sounds()

            self._rebuild_gesture_rows()
            self._rebuild_soundboard()
            self._rebuild_effect_sound_rows()
            self._sync_controls_from_settings()
        except Exception as exc:
            self._warn_popup("Preset load failed", str(exc))
            self._log(f"Preset load failed: {exc}")

    def _restore_add_pngs_from_settings(self):
        """Reload the Add PNG list from settings.json (also used when loading a preset)."""
        self.add_png_items = []
        self._selected_add_png_id = None
        eff = self._get_add_png_effect()
        if eff is None or not hasattr(eff, "add_png"):
            return
        try:
            eff.fade_seconds = float(self.settings.get(
                "add_png_fade_seconds", self.settings.get("transform_fade_seconds", 0.45)))
        except (TypeError, ValueError):
            pass
        saved_items = self.settings.get("add_pngs", [])
        if not isinstance(saved_items, list):
            saved_items = []
        for it in saved_items:
            if not isinstance(it, dict):
                continue
            path = it.get("path")
            if not path or not os.path.exists(path):
                continue
            img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
            if img is None:
                continue
            item_id = eff.add_png(path, img=img)
            if not item_id:
                continue
            eff.set_size_scale(max(10, min(300, int(it.get("size_pct", 100)))) / 100.0, item_id=item_id)
            eff.set_anchor_mode(str(it.get("anchor_mode", "auto")), item_id=item_id)
            eff.set_manual_offset(int(it.get("offset_x", 0)), int(it.get("offset_y", 0)), item_id=item_id)
            self.add_png_items.append({"id": item_id, "path": path})
        if self.add_png_items:
            self._selected_add_png_id = self.add_png_items[-1]["id"]
        if hasattr(self, "state") and isinstance(self.state, dict):
            self.state["selected_add_png_id"] = self._selected_add_png_id

    def _restore_text_overlay_from_settings(self):
        """Push saved text-overlay settings into the effect and its controls."""
        eff = self.loader.instances.get("text_overlay")
        if eff is not None:
            for setter, key, default in (
                ("set_text", "text_overlay_text", ""),
                ("set_font_size", "text_overlay_size", 32),
                ("set_font_family", "text_overlay_font", ""),
                ("set_bold", "text_overlay_bold", False),
                ("set_italic", "text_overlay_italic", False),
                ("set_shadow", "text_overlay_shadow", False),
                ("set_align", "text_overlay_align", "left"),
            ):
                fn = getattr(eff, setter, None)
                if fn is None:
                    continue
                try:
                    fn(self.settings.get(key, default))
                except Exception:
                    pass
            color_fn = getattr(eff, "set_color", None)
            if color_fn is not None:
                try:
                    color_fn(*self.text_overlay_color)
                except Exception:
                    pass
            pos_fn = getattr(eff, "set_offset", None) or getattr(eff, "set_position", None)
            if pos_fn is not None:
                try:
                    pos_fn(int(self.settings.get("text_overlay_pos_x", 0)),
                           int(self.settings.get("text_overlay_pos_y", 0)))
                except Exception:
                    pass
        try:
            self.text_overlay_color = tuple(int(v) for v in self.settings.get(
                "text_overlay_color", [255, 255, 255]))
        except (TypeError, ValueError):
            self.text_overlay_color = (255, 255, 255)

    def _sync_controls_from_settings(self):
        def set_value(widget, value, method="setValue"):
            if widget is None:
                return
            widget.blockSignals(True)
            try:
                getattr(widget, method)(value)
            except Exception:
                pass
            widget.blockSignals(False)

        set_value(getattr(self, "theme_combo", None),
                  str(self.settings.get("theme", "Monochrome")), "setCurrentText")
        # UI mode combo is easy to miss here, but I left it alone for now.
        wh = (int(self.settings.get("width", 640)),
              int(self.settings.get("height", 480)))
        res_combo = getattr(self, "res_combo", None)
        if res_combo is not None:
            idx = res_combo.findData(wh)
            if idx >= 0:
                set_value(res_combo, idx, "setCurrentIndex")
        set_value(getattr(self, "fps_spin", None), int(self.settings.get("fps", 30)))
        set_value(getattr(self, "vcam_edit", None),
                  str(self.settings.get("vcam_device", "")), "setText")
        selector_combo = getattr(self, "selector_combo", None)
        if selector_combo is not None:
            idx = selector_combo.findData(str(self.settings.get("selector_mode", "preview")))
            if idx >= 0:
                set_value(selector_combo, idx, "setCurrentIndex")
        chroma_pct = int(round(float(self.settings.get("chroma_similarity", 0.35)) * 100))
        set_value(getattr(self, "chroma_slider", None), chroma_pct)
        if hasattr(self, "chroma_value_label"):
            self.chroma_value_label.setText(f"{chroma_pct}%")
        set_value(getattr(self, "fade_spin_settings", None),
                  float(self.settings.get("fade_seconds", 1.0)))
        set_value(getattr(self, "transform_size_slider", None),
                  max(50, min(300, int(self.settings.get("transform_size_percent", 100)))))
        set_value(getattr(self, "transform_size_spin", None),
                  max(50, min(300, int(self.settings.get("transform_size_percent", 100)))))
        anchor_combo = getattr(self, "transform_anchor_combo", None)
        if anchor_combo is not None:
            idx = anchor_combo.findData(str(self.settings.get("transform_anchor_mode", "auto")))
            if idx >= 0:
                set_value(anchor_combo, idx, "setCurrentIndex")
        set_value(getattr(self, "transform_offset_x_spin", None),
                  int(self.settings.get("transform_offset_x", 0)))
        set_value(getattr(self, "transform_offset_y_spin", None),
                  int(self.settings.get("transform_offset_y", 0)))
        set_value(getattr(self, "transform_fade_spin", None),
                  float(self.settings.get(
                      "add_png_fade_seconds", self.settings.get("transform_fade_seconds", 0.45))))
        set_value(getattr(self, "text_overlay_edit", None),
                  str(self.settings.get("text_overlay_text", "")), "setText")
        set_value(getattr(self, "text_overlay_size_spin", None),
                  int(self.settings.get("text_overlay_size", 32)))
        for cb_name, key in (("text_overlay_bold_cb", "text_overlay_bold"),
                             ("text_overlay_italic_cb", "text_overlay_italic"),
                             ("text_overlay_shadow_cb", "text_overlay_shadow")):
            cb = getattr(self, cb_name, None)
            if cb is not None:
                cb.blockSignals(True)
                cb.setChecked(bool(self.settings.get(key, False)))
                cb.blockSignals(False)
        align_combo = getattr(self, "text_overlay_align_combo", None)
        if align_combo is not None:
            idx = align_combo.findData(str(self.settings.get("text_overlay_align", "left")))
            if idx >= 0:
                set_value(align_combo, idx, "setCurrentIndex")
        set_value(getattr(self, "text_overlay_offset_x_spin", None),
                  int(self.settings.get("text_overlay_pos_x", 0)))
        set_value(getattr(self, "text_overlay_offset_y_spin", None),
                  int(self.settings.get("text_overlay_pos_y", 0)))
        color_btn = getattr(self, "text_overlay_color_btn", None)
        if color_btn is not None:
            r, g, b = self.text_overlay_color
            color_btn.setStyleSheet(
                f"background-color: rgb({r},{g},{b});")
        if hasattr(self, "text_overlay_font_combo"):
            idx = self.text_overlay_font_combo.findData(
                str(self.settings.get("text_overlay_font", "")))
            if idx >= 0:
                set_value(self.text_overlay_font_combo, idx, "setCurrentIndex")
        if hasattr(self, "_sync_add_png_controls_from_selection"):
            self._sync_add_png_controls_from_selection()
        cam_combo = getattr(self, "cam_combo", None)
        if cam_combo is not None:
            try:
                cam_idx = int(self.settings.get("camera_index", -1))
            except (TypeError, ValueError):
                cam_idx = -1
            idx = cam_combo.findData(cam_idx)
            if idx >= 0:
                set_value(cam_combo, idx, "setCurrentIndex")
        flip_btn = getattr(self, "flip_preview_btn", None)
        if flip_btn is not None:
            flip_btn.blockSignals(True)
            flip_btn.setChecked(self._preview_mirrored)
            flip_btn.setText("Flip Preview: " + ("ON" if self._preview_mirrored else "OFF"))
            flip_btn.blockSignals(False)
        self._update_chroma_color_btn()

    # ---- tab 6: HTTP API ----
    def _build_api_tab(self):
        tab = QWidget()
        t = QVBoxLayout(tab)
        t.setContentsMargins(8, 8, 8, 8)
        info = QLabel(
            f"HTTP API on http://127.0.0.1:{API_PORT}\n\n"
            "GET  /                    → health check\n"
            "GET  /viewer              → live preview page (OBS Browser Source)\n"
            "GET  /video.mjpg          → MJPEG video stream\n"
            "GET  /api/status          → running state, camera, active effects\n"
            "GET  /api/effects         → effect list with active states\n"
            "GET  /api/sounds          → loaded sounds\n"
            "GET  /api/gestures        → gesture bindings\n"
            "POST /api/effect/<name>   → toggle effect (?active=1/0 to set)\n"
            "POST /api/sound/<name>    → play a soundboard sound\n"
            "POST /api/sounds/stop     → stop all playing sounds")
        info.setStyleSheet("font-family: 'DejaVu Sans Mono', monospace;")
        info.setWordWrap(True)
        t.addWidget(info)
        t.addWidget(QLabel("Requests:"))
        self.api_log = QTextEdit()
        self.api_log.setReadOnly(True)
        t.addWidget(self.api_log, 1)
        clear_btn = QPushButton("Clear Log")
        clear_btn.clicked.connect(self.api_log.clear)
        t.addWidget(clear_btn)
        return tab

    # ------------------------------------------------------------------ effects control

    # ---- OG UI builders (legacy layout helpers) ----

    def _og_add_tab(self, widget, label, tabs=None):
        # Wrap each tab in a scroll area so its contents keep their natural
        # height and scroll vertically instead of being squeezed/pinched
        # into whatever height the window happens to have. widgetResizable
        # lets the content still stretch to fill a taller window.
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        widget.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        scroll.setWidget(widget)
        (self.tabs if tabs is None else tabs).addTab(scroll, label)

    def _og_build_ui(self):
        # The OG layout owns its own spacing/tab sizing. Clear the New-mode
        # layout handle so mode helpers don't keep poking it.
        self._main_layout = None
        central = QWidget()
        self.setCentralWidget(central)
        layout = QHBoxLayout(central)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(10)

        # Left 3/4: preview (2/3) over the fixed tool tabs (1/3). Right 1/4: the rest.
        free = QSizePolicy.Policy.Ignored
        left = QWidget()
        left.setSizePolicy(free, free)
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.setSpacing(6)
        self.preview_label = QLabel()
        self.preview_label.setMinimumSize(320, 240)
        self.preview_label.setSizePolicy(free, free)
        self.preview_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview_label.setStyleSheet(
            "background-color: #0A090A; color: #838283; "
            "border: 1px solid #302E31;"
        )
        self.preview_label.setScaledContents(False)
        self.preview_label.setMouseTracking(True)
        self.preview_label.installEventFilter(self)
        left_layout.addWidget(self.preview_label, 2)
        self.bottom_tabs = self._make_panel_tabs()
        left_layout.addWidget(self.bottom_tabs, 1)
        layout.addWidget(left, 3)

        self.tabs = self._make_panel_tabs()
        self.tabs.setMinimumWidth(320)
        self.tabs.currentChanged.connect(self._on_tab_changed)
        layout.addWidget(self.tabs, 1)

        effects = self._og_build_effects_tab()  # also creates the image boxes
        bottom = self.bottom_tabs
        self._og_add_tab(self._og_build_gestures_tab(), "Hand Gestures", bottom)
        self._og_add_tab(self._og_build_air_tab(), "Air Draw", bottom)
        self._og_add_tab(self._og_build_overlay_tab("face_overlay"), "Face Overlay", bottom)
        self._og_add_tab(self._og_build_overlay_tab("full_overlay"), "Full Overlay", bottom)
        self._og_add_tab(self._og_build_custom_tab(), "Custom Overlay", bottom)
        self._og_add_tab(self._og_build_text_tab(), "Text Overlay", bottom)
        self._og_add_tab(self._og_build_soundboard_tab(), "Sounds", bottom)
        self._og_add_tab(self._og_build_extensions_tab(), "Extensions", bottom)
        self._og_add_tab(effects, "Effects")
        self._og_add_tab(self._og_build_uploaded_tab(), "Uploaded")
        self._og_add_tab(self._og_build_sound_assign_tab(), "Assign")
        self._og_add_tab(self._build_presets_tab(), "Presets")
        self._og_add_tab(self._og_build_settings_tab(), "Settings")
        self._og_add_tab(self._og_build_api_tab(), "Debug")
        self._two_column_buttons(central)

    def _make_panel_tabs(self):
        tabs = QTabWidget()
        tabs.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        tabs.setDocumentMode(True)
        bar = tabs.tabBar()
        bar.setObjectName("panelTabs")
        bar.setExpanding(False)
        bar.setDrawBase(False)
        return tabs

    def _og_build_uploaded_tab(self):
        tab = QWidget()
        t = QVBoxLayout(tab)
        t.setContentsMargins(8, 8, 8, 8)
        upload = QPushButton("Upload Images")
        upload.clicked.connect(self._upload_images)
        t.addWidget(upload)
        self.upload_list = QListWidget()
        self.upload_list.setViewMode(QListWidget.ViewMode.IconMode)
        self.upload_list.setResizeMode(QListWidget.ResizeMode.Adjust)
        self.upload_list.setMovement(QListWidget.Movement.Static)
        self.upload_list.setIconSize(QSize(80, 80))
        self.upload_list.setSpacing(6)
        self.upload_list.setMinimumHeight(360)
        self.upload_list.itemDoubleClicked.connect(
            lambda item: self._set_transform_image(item.data(Qt.ItemDataRole.UserRole)))
        t.addWidget(self.upload_list, 1)
        for text, action in (("Use as PNG", self._set_transform_image),
                             ("Use as Overlay", self._set_overlay_image),
                             ("Remove from list", self._forget_upload)):
            btn = QPushButton(text)
            btn.clicked.connect(lambda _c=False, fn=action: self._with_upload(fn))
            t.addWidget(btn)
        saved = [self.settings.get("overlay_image_path")]
        saved += [p.get("path") for p in self.settings.get("add_pngs", []) if isinstance(p, dict)]
        saved += list(self.settings.get("uploads", []))
        for path in saved:
            if isinstance(path, str) and os.path.isfile(path):
                self._show_upload(path)
        return tab

    def _upload_images(self):
        paths, _filt = QFileDialog.getOpenFileNames(
            self, "Upload images", str(Path.home()),
            "Image files (*.png *.jpg *.jpeg *.bmp *.gif);;All files (*)")
        for path in paths:
            self._remember_upload(path)

    def _show_upload(self, path: str):
        items = getattr(self, "upload_list", None)
        if not _widget_alive(items):
            return
        for i in range(items.count()):
            if items.item(i).data(Qt.ItemDataRole.UserRole) == path:
                return
        item = QListWidgetItem(QIcon(path), "")
        item.setData(Qt.ItemDataRole.UserRole, path)
        item.setToolTip(os.path.basename(path))
        items.addItem(item)

    def _remember_upload(self, path: str):
        uploads = self.settings.setdefault("uploads", [])
        if path not in uploads:
            uploads.append(path)
            self._save_settings()
        self._show_upload(path)

    def _with_upload(self, action):
        item = self.upload_list.currentItem()
        if item is not None:
            action(item.data(Qt.ItemDataRole.UserRole))

    def _forget_upload(self, path: str):
        uploads = self.settings.get("uploads", [])
        if path in uploads:
            uploads.remove(path)
            self._save_settings()
        self.upload_list.takeItem(self.upload_list.currentRow())

    @staticmethod
    def _og_split_tab():
        """A tab with options on the left and a preview on the right."""
        tab = QWidget()
        row = QHBoxLayout(tab)
        row.setContentsMargins(8, 8, 8, 8)
        left = QVBoxLayout()
        right = QVBoxLayout()
        row.addLayout(left, 1)
        row.addLayout(right)
        return tab, left, right

    def _og_add_preview(self, right, empty_text):
        label = self._og_make_preview_label()
        label.setFixedSize(260, 180)
        caption = QLabel(empty_text)
        caption.setFixedWidth(260)
        caption.setWordWrap(True)
        caption.setAlignment(Qt.AlignmentFlag.AlignHCenter)
        right.addWidget(label)
        right.addWidget(caption)
        right.addStretch(1)
        return label, caption

    def _og_build_overlay_tab(self, name):
        """Face Overlay / Full Overlay tab. Both use the same overlay image."""
        tab, left, right = self._og_split_tab()
        btn = QPushButton(f"{self.TOGGLE_LABELS[name]}: OFF")
        btn.clicked.connect(lambda _c=False, n=name: self._toggle_effect(n))
        left.addWidget(btn)
        self._toggle_buttons[name] = btn
        pick_btn = QPushButton("Pick Overlay Image")
        pick_btn.clicked.connect(self._pick_overlay_image)
        left.addWidget(pick_btn)
        fade_row = QHBoxLayout()
        fade_row.addWidget(QLabel("Fade seconds:"))
        spin = QDoubleSpinBox()
        spin.setRange(0.0, 10.0)
        spin.setSingleStep(0.1)
        spin.setValue(float(self.settings.get("fade_seconds", 1.0)))
        fade_row.addWidget(spin)
        fade_row.addStretch(1)
        left.addLayout(fade_row)
        left.addStretch(1)
        preview = self._og_add_preview(right, "No overlay image selected")
        if name == "face_overlay":
            self.fade_spin = spin
            spin.valueChanged.connect(self._on_fade_changed)
            self.overlay_preview_label, self.overlay_caption = preview
        else:
            # one shared fade value: keep the two boxes in step
            spin.valueChanged.connect(self.fade_spin.setValue)
            self.fade_spin.valueChanged.connect(spin.setValue)
            self.full_preview_label, self.full_caption = preview
        return tab

    def _og_build_custom_tab(self):
        tab, left, right = self._og_split_tab()
        # Add PNG: stack as many as you want, click a row to boss it around.
        tx = QFrame()
        tx_lay = QVBoxLayout(tx)
        tx_lay.addWidget(QLabel("Custom Overlay"))
        _tx_btn = QPushButton(f"{self.TOGGLE_LABELS['transform_png']}: OFF")
        _tx_btn.clicked.connect(lambda _c=False: self._toggle_effect("transform_png"))
        tx_lay.addWidget(_tx_btn)
        self._toggle_buttons["transform_png"] = _tx_btn

        add_png_btn = QPushButton("Add PNG")
        add_png_btn.clicked.connect(self._pick_transform_image)
        tx_lay.addWidget(add_png_btn)

        tx_lay.addWidget(QLabel("PNGs (click a row to edit; drag on preview to reposition):"))
        self.add_png_list_container = QWidget()
        self.add_png_list_layout = QVBoxLayout(self.add_png_list_container)
        self.add_png_list_layout.setContentsMargins(0, 0, 0, 0)
        self.add_png_list_layout.setSpacing(4)
        tx_lay.addWidget(self.add_png_list_container)

        # Size is per-PNG, so one giant sticker does not bully the rest.
        size_row = QHBoxLayout()
        size_row.addWidget(QLabel("Selected PNG size:"))
        self.transform_size_slider = QSlider(Qt.Orientation.Horizontal)
        self.transform_size_slider.setRange(10, 300)
        self.transform_size_slider.setSingleStep(1)
        self.transform_size_slider.setPageStep(10)
        self.transform_size_slider.setValue(100)
        size_row.addWidget(self.transform_size_slider, 1)
        self.transform_size_spin = QSpinBox()
        self.transform_size_spin.setRange(10, 300)
        self.transform_size_spin.setSuffix("%")
        self.transform_size_spin.setValue(100)
        self.transform_size_spin.setFixedWidth(72)
        size_row.addWidget(self.transform_size_spin)
        tx_lay.addLayout(size_row)
        self.transform_size_slider.valueChanged.connect(self._on_transform_size_changed)
        self.transform_size_spin.valueChanged.connect(self._on_transform_size_changed)

        # Anchor decides how the PNG sticks to the person (or refuses to).
        anchor_row = QHBoxLayout()
        anchor_row.addWidget(QLabel("Anchor:"))
        self.transform_anchor_combo = QComboBox()
        self.transform_anchor_combo.addItem("Auto", "auto")
        self.transform_anchor_combo.addItem("Bottom (standing)", "bottom")
        self.transform_anchor_combo.addItem("Middle (sitting)", "middle")
        self.transform_anchor_combo.addItem("Off (free placement)", "none")
        self.transform_anchor_combo.currentIndexChanged.connect(self._on_transform_anchor_changed)
        anchor_row.addWidget(self.transform_anchor_combo, 1)
        tx_lay.addLayout(anchor_row)
        self.transform_anchor_label = QLabel("Anchor: no PNG added")
        self.transform_anchor_label.setWordWrap(True)
        tx_lay.addWidget(self.transform_anchor_label)

        # Nudge the selected PNG by hand when auto-anchor has the wrong idea.
        offset_row = QHBoxLayout()
        offset_row.addWidget(QLabel("Position X:"))
        self.transform_offset_x_spin = QSpinBox()
        self.transform_offset_x_spin.setRange(-4096, 4096)
        self.transform_offset_x_spin.setSingleStep(10)
        self.transform_offset_x_spin.setValue(0)
        self.transform_offset_x_spin.setFixedWidth(90)
        offset_row.addWidget(self.transform_offset_x_spin)
        offset_row.addWidget(QLabel("Position Y:"))
        self.transform_offset_y_spin = QSpinBox()
        self.transform_offset_y_spin.setRange(-4096, 4096)
        self.transform_offset_y_spin.setSingleStep(10)
        self.transform_offset_y_spin.setValue(0)
        self.transform_offset_y_spin.setFixedWidth(90)
        offset_row.addWidget(self.transform_offset_y_spin)
        reset_btn = QPushButton("Reset position")
        reset_btn.setFixedWidth(100)
        reset_btn.clicked.connect(self._on_transform_offset_reset)
        offset_row.addWidget(reset_btn)
        offset_row.addStretch(1)
        tx_lay.addLayout(offset_row)
        self.transform_offset_x_spin.valueChanged.connect(self._on_transform_offset_changed)
        self.transform_offset_y_spin.valueChanged.connect(self._on_transform_offset_changed)

        # Fade for all Add PNGs; individual ego separate.
        tx_fade_row = QHBoxLayout()
        tx_fade_row.addWidget(QLabel("Fade seconds:"))
        self.transform_fade_spin = QDoubleSpinBox()
        self.transform_fade_spin.setRange(0.0, 10.0)
        self.transform_fade_spin.setSingleStep(0.1)
        self.transform_fade_spin.setValue(float(self.settings.get("add_png_fade_seconds", self.settings.get("transform_fade_seconds", 0.45))))
        self.transform_fade_spin.valueChanged.connect(self._on_transform_fade_changed)
        tx_fade_row.addWidget(self.transform_fade_spin)
        tx_fade_row.addStretch(1)
        tx_lay.addLayout(tx_fade_row)

        left.addWidget(tx)
        left.addStretch(1)
        self.transform_preview_label, self.transform_caption = self._og_add_preview(
            right, "No PNGs added")
        return tab

    def _og_build_text_tab(self):
        tab = QWidget()
        t = QVBoxLayout(tab)
        t.setContentsMargins(8, 8, 8, 8)
        quick = self._toggle_buttons.get("text_overlay")
        panel = self._build_text_overlay_panel(compact=True)
        if quick is not None:  # keep the Quick Toggles button in step too
            self._extra_toggles = [("text_overlay", quick)]
        # spread the panel over two columns so it fits the short bottom area
        old = panel.layout()
        rest = [old.takeAt(5) for _ in range(old.count() - 5)]
        columns = QHBoxLayout()
        second = QVBoxLayout()
        for item in rest:
            if item.widget() is not None:
                second.addWidget(item.widget())
            else:
                second.addLayout(item.layout())
        second.addStretch(1)
        first = QVBoxLayout()
        while old.count():
            item = old.takeAt(0)
            if item.widget() is not None:
                first.addWidget(item.widget())
            else:
                first.addLayout(item.layout())
        first.addStretch(1)
        columns.addLayout(first, 1)
        columns.addLayout(second, 1)
        old.addLayout(columns)
        t.addWidget(panel)
        t.addStretch(1)
        return tab

    @staticmethod
    def _two_column_buttons(root):
        """Turn every stack of full-width buttons into two columns."""
        for lay in root.findChildren(QVBoxLayout):
            i = 0
            while i < lay.count():
                run = []
                while i + len(run) < lay.count():
                    widget = lay.itemAt(i + len(run)).widget()
                    if not isinstance(widget, QPushButton):
                        break
                    run.append(widget)
                if len(run) > 1:
                    for _ in run:
                        lay.takeAt(i)
                    grid = QGridLayout()
                    grid.setSpacing(6)
                    for n, btn in enumerate(run):
                        grid.addWidget(btn, n // 2, n % 2)
                    lay.insertLayout(i, grid)
                i += 1

    def _og_build_effects_tab(self):
        tab = QWidget()
        t = QVBoxLayout(tab)
        t.setContentsMargins(8, 8, 8, 8)
        t.setSpacing(6)

        cam_box = QFrame()
        cam_lay = QVBoxLayout(cam_box)
        cam_lay.setContentsMargins(10, 8, 10, 8)
        cam_lay.setSpacing(6)
        cam_lay.addWidget(QLabel("Camera / Output"))
        cam_row = QHBoxLayout()
        cam_row.addWidget(QLabel("Input:"))
        self.cam_combo = QComboBox()
        for c in self.available_cameras:
            self.cam_combo.addItem(platform_layer.camera_label(c), c)
        if not self.available_cameras:
            self.cam_combo.addItem("(no cameras found)", -1)
        cam_row.addWidget(self.cam_combo, 1)
        cam_lay.addLayout(cam_row)
        row2 = QHBoxLayout()
        self.start_btn = QPushButton("Start")
        self.start_btn.clicked.connect(self._start)
        self.stop_btn = QPushButton("Stop")
        self.stop_btn.setEnabled(False)
        self.stop_btn.clicked.connect(self._on_stop_clicked)
        row2.addWidget(SegSwitch((self.start_btn, self.stop_btn)))
        row2.addStretch(1)
        self.start_btn.clicked.connect(self._sync_run_switch)
        self.stop_btn.clicked.connect(self._sync_run_switch)
        self.stop_btn.setChecked(True)
        cam_lay.addLayout(row2)
        t.addWidget(cam_box)

        qx = QFrame()
        qx_lay = QVBoxLayout(qx)
        qx_lay.setContentsMargins(10, 8, 10, 8)
        qx_lay.setSpacing(6)
        qx_lay.addWidget(QLabel("Quick Toggles"))
        grid = QGridLayout()
        grid.setSpacing(6)
        names = ("goku_teleport", "face_pixelate", "glitch", "ascii",
                 "watchdog-Ayelinn(WIP)", "text_overlay")
        for n, name in enumerate(names):
            btn = QPushButton(f"{self.TOGGLE_LABELS[name]}: OFF")
            btn.clicked.connect(lambda _c=False, e=name: self._toggle_effect(e))
            grid.addWidget(btn, n // 2, n % 2)
            self._toggle_buttons[name] = btn
        release_btn = QPushButton("Release All")
        release_btn.clicked.connect(self._release_all_effects)
        grid.addWidget(release_btn, len(names) // 2, len(names) % 2)
        qx_lay.addLayout(grid)
        # Pixel block size for Face Pixelate; updates the preview live.
        size_row = QHBoxLayout()
        size_row.addWidget(QLabel("Pixel size:"))
        self.pixel_size_combo = QComboBox()
        self.pixel_size_combo.addItems(["8", "16", "32", "64"])
        self.pixel_size_combo.setCurrentText("32")
        self.pixel_size_combo.currentTextChanged.connect(self._on_pixel_size_changed)
        size_row.addWidget(self.pixel_size_combo)
        size_row.addStretch(1)
        qx_lay.addLayout(size_row)
        t.addWidget(qx)

        bg = QFrame()
        bg_lay = QVBoxLayout(bg)
        bg_lay.addWidget(QLabel("Background"))
        bg_btn = QPushButton("Recapture Background")
        bg_btn.clicked.connect(self._request_bg_capture)
        bg_lay.addWidget(bg_btn)
        _disappear_btn = QPushButton(f"{self.TOGGLE_LABELS['disappear']}: OFF")
        _disappear_btn.setToolTip(
            "Manually hide/show yourself using the captured background. "
            "Independent of Add PNG.")
        _disappear_btn.clicked.connect(
            lambda _c=False: self._toggle_effect("disappear"))
        bg_lay.addWidget(_disappear_btn)
        self._toggle_buttons["disappear"] = _disappear_btn
        # Snapshot of the empty room for Goku/Glitch and Disappear.
        # Fixed box so recapture cannot stretch the panel.
        bg_lay.addWidget(QLabel("Preview:"))
        self.background_preview_label = self._og_make_preview_label()
        bg_lay.addWidget(self.background_preview_label, 0, Qt.AlignmentFlag.AlignHCenter)
        self.background_caption = QLabel("Background: not captured")
        self.background_caption.setWordWrap(True)
        self.background_caption.setAlignment(Qt.AlignmentFlag.AlignHCenter)
        bg_lay.addWidget(self.background_caption)
        self.bg_status_label = QLabel("Background: not captured")
        bg_lay.addWidget(self.bg_status_label)
        t.addWidget(bg)

        t.addStretch(1)
        return tab

