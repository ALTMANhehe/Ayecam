"""Settings tab, themes and presets."""

import os
import time
import json
import copy
from pathlib import Path

from pipeline import platform as platform_layer
from PyQt6.QtWidgets import (
    QApplication, QWidget, QVBoxLayout, QHBoxLayout, QLabel,
    QPushButton, QComboBox, QLineEdit, QFileDialog, QFrame, QListWidget,
    QListWidgetItem, QDoubleSpinBox, QSpinBox, QSlider, QColorDialog,
    QSizePolicy,
)
from PyQt6.QtGui import (
    QColor,
)
from PyQt6.QtCore import Qt, QByteArray

from app.config import (
    TRIGGER_MODES,
)
from engine.gestures import (
    save_bindings, _Gate,
)
from ui.themes import (
    CLASSIC_QSS_PATCH, DEFAULT_CUSTOM_COLORS, MONOCHROME_QSS, THEMES,
    _build_custom_qss, _contrast_text, _normalize_hex_color,
)
from ui.settings_store import PRESETS_FILE, _load_settings
from ui.common import PANEL_QSS


class SettingsTabMixin:
    def _restore_window_geometry(self):
        raw = self.settings.get("window_geometry")
        if not raw:
            return
        try:
            data = (QByteArray.fromHex(raw.encode("ascii"))
                    if isinstance(raw, str) else QByteArray(bytes(raw)))
            if not data.isEmpty() and self.restoreGeometry(data):
                return
        except Exception:
            pass
        self.resize(1280, 800)

    def _custom_theme_colors(self):
        raw = self.settings.get("custom_theme")
        if not isinstance(raw, dict):
            raw = {}
        return {k: _normalize_hex_color(raw.get(k), v) for k, v in DEFAULT_CUSTOM_COLORS.items()}

    def _theme_qss_for(self, name: str) -> str:
        if name == "Custom":
            return _build_custom_qss(self._custom_theme_colors())
        return THEMES.get(name, MONOCHROME_QSS) or MONOCHROME_QSS

    def _apply_theme(self, name: str):
        qss = self._theme_qss_for(name)
        # Classic-only UI
        qss = qss + CLASSIC_QSS_PATCH + PANEL_QSS
        app = QApplication.instance()
        if app is not None:
            app.setStyleSheet(qss)
        self._theme_qss = qss
        if hasattr(self, "tabs"):
            self.tabs.tabBar().update()
        if hasattr(self, "_sync_custom_theme_controls"):
            self._sync_custom_theme_controls()
        self._apply_button_icons()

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
