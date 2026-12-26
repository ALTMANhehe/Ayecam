"""UI handlers/runtime methods (mixed into CarpQt).

Ownership (split plan): Person B (UI/settings) for controls/settings/presets.
Some handlers touch worker/runtime wiring (shared with Person A/C) - keep thin.
"""

from __future__ import annotations

import copy
import json
import os
import time
import threading
import urllib.parse
from pathlib import Path

import cv2
import numpy as np

from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QPushButton, QComboBox, QLineEdit, QTextEdit, QTabWidget,
    QTableWidget, QTableWidgetItem, QFileDialog, QFrame, QGridLayout,
    QListWidget, QListWidgetItem, QScrollArea, QCheckBox, QSlider,
    QDoubleSpinBox, QSpinBox, QColorDialog, QMessageBox, QHeaderView,
    QSizePolicy, QApplication, QToolTip,
)
from PyQt6.QtGui import QColor, QDesktopServices, QPixmap, QImage, QIcon, QPainter
from PyQt6.QtCore import Qt, QUrl, QTimer, QThread, QEvent, QPoint, QPointF

from pipeline import platform as platform_layer
from pipeline.worker import CarpWorker
from app.config import HERE, GESTURE_HOLD_SECONDS, TRIGGER_MODES, EFFECTS_DIR
from engine.gestures import save_bindings
from ui.settings_store import (
    ALERT_SOUND, API_PORT, PRESETS_FILE, SETTINGS_FILE, SOUNDS_FILE,
    _play_sound_file, _stop_all_sounds, save_settings, _prune_sound_procs,
)
from ui.tabs import _widget_alive
from ui.themes import THEMES, _normalize_hex_color, DEFAULT_CUSTOM_COLORS, _contrast_text

try:
    import text_overlay as text_overlay_fonts
except Exception:
    text_overlay_fonts = None


class HandlersMixin:
    def _refresh_effects_list(self):
        names = self.loader.reload()
        self.effect_names = names
        if hasattr(self, "effects_label"):
            self.effects_label.setText(f"Effects: {len(names)} loaded")
        self._log("Effects reloaded: " + (", ".join(names) if names else "(none)"))
        self._rebuild_gesture_rows()
        self._refresh_image_previews()

    def _import_script(self):
        path, _filt = QFileDialog.getOpenFileName(
            self, "Import effect script", str(Path.home()),
            "Python files (*.py);;All files (*)")
        if not path:
            return
        try:
            name = os.path.basename(path)
            added = self.settings.setdefault("extensions", [])
            dst = os.path.join(EFFECTS_DIR, name)
            if os.path.exists(dst) and name not in added:
                self._warn_popup("Import failed", f"{name} is a built-in script. Rename your file.")
                return
            with open(path, "r", encoding="utf-8") as src, \
                    open(dst, "w", encoding="utf-8") as out:
                out.write(src.read())
            if name not in added:
                added.append(name)
                self._save_settings()
            self._reload_scripts()
            self._log(f"Imported {os.path.basename(path)}")
        except Exception as exc:
            self._warn_popup("Import failed", str(exc))

    def _toggle_effect(self, effect_name: str):
        """Toggle an effect on/off (button text syncs via the poll timer)."""
        # Add PNG uses canonical name add_png in code but UI key is transform_png historically.
        canonical = effect_name
        if effect_name == "transform_png" and "add_png" in self.loader.instances:
            canonical = "add_png"
        if canonical not in self.loader.instances and effect_name not in self.loader.instances:
            self._log(f"Effect '{effect_name}' not found")
            return
        key = "transform_png" if effect_name in ("transform_png", "add_png") else effect_name
        new_state = not self.forced_effects.get(key, False)
        self.forced_effects[key] = new_state
        if key == "transform_png":
            self.forced_effects["add_png"] = new_state
        self._log(f"{self.TOGGLE_LABELS.get(key, key)}: {'ON' if new_state else 'OFF'}")
        if key == "disappear" and new_state and self.state.get("background") is None:
            self._log("Disappear needs a captured background — click Recapture Background.")

    def _release_all_effects(self):
        for effect_name in list(self.forced_effects.keys()):
            self.forced_effects[effect_name] = False
        for g in self.gesture_list:
            s = self.state["gesture_state"][g]
            s["pressed"] = False
            s["press_start"] = None
            s["release_start"] = time.monotonic()
            s["just_pressed"] = False
            self.state["effect_toggles"][g] = False
        self._log("Released all forced effects.")

    def _make_preview_label(self):
        """Black preview box for imported images/backgrounds.

        It stays compact, but is big enough to actually see what you picked.
        """
        label = QLabel()
        label.setFixedSize(120, 90)
        label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        label.setStyleSheet(
            "background-color: #000; color: #888; border: 1px solid #444; "
            "border-radius: 8px;")
        return label

    @staticmethod
    def _scaled_pixmap(img: np.ndarray, max_w: int = 116, max_h: int = 86) -> QPixmap:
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
    def _short_display_name(path, limit: int = 32) -> str:
        """Bounded filename for captions so a long name cannot widen the panel."""
        name = os.path.basename(path) if path else "selected image"
        if len(name) <= limit:
            return name
        return name[:limit - 3] + "..."

    def _refresh_image_previews(self):
        """Refresh overlay preview and Add PNG list/selection preview."""
        if True:  # classic-only UI
            self._og_refresh_image_previews()
            return

        def _show(label, caption, img, path, empty_text):
            if not _widget_alive(label) or not _widget_alive(caption):
                return
            if img is None:
                label.setPixmap(QPixmap())
                label.setText("No image")
                caption.setText(empty_text)
                label.setToolTip(empty_text)
                return
            label.setPixmap(self._scaled_pixmap(img))
            size = f"{img.shape[1]}x{img.shape[0]}"
            text = f"{self._short_display_name(path)} ({size})"
            caption.setText(text)
            label.setToolTip(f"{os.path.basename(path) if path else text} ({size})")

        _show(self.overlay_preview_label, self.overlay_caption,
              self._load_image_slot("face_overlay", "overlay_img"),
              self.overlay_path, "No overlay image selected")

        selected = self._get_selected_add_png_item()
        if selected is not None and selected.get("img") is not None:
            _show(self.transform_preview_label, self.transform_caption,
                  selected.get("img"), selected.get("path"), "No PNGs added")
            n = len(getattr(self, "add_png_items", []))
            if _widget_alive(self.transform_caption):
                self.transform_caption.setText(
                    f"Selected: {self._short_display_name(selected.get('path'))} "
                    f"({selected.get('img').shape[1]}x{selected.get('img').shape[0]})  |  {n} PNG(s)")
        elif _widget_alive(self.transform_preview_label) and _widget_alive(self.transform_caption):
            self.transform_preview_label.setPixmap(QPixmap())
            self.transform_preview_label.setText("No image")
            self.transform_caption.setText("No PNGs added")
        self._refresh_add_png_list_ui()

    def _load_image_slot(self, effect_name: str, attr: str):
        """Return the effect's current image slot, or None."""
        eff = self.loader.instances.get(effect_name)
        if eff is None:
            return None
        return getattr(eff, attr, None)

    def _set_overlay_image(self, path: str, source: str = ""):
        try:
            img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
            if img is None:
                self._log(f"Failed to load image: {path}")
                return
            for eff_name in ("face_overlay", "full_overlay"):
                eff = self.loader.instances.get(eff_name)
                if eff is not None:
                    eff.overlay_img = img
            self.overlay_path = path
            self._remember_upload(path)
            self._refresh_image_previews()
            self._log(f"Overlay image set{source}: {os.path.basename(path)}")
        except Exception as exc:
            self._log(f"Error loading image: {exc}")

    def _pick_overlay_image(self):
        path, _filt = QFileDialog.getOpenFileName(
            self, "Pick overlay image", str(Path.home()),
            "Image files (*.png *.jpg *.jpeg *.bmp *.gif);;All files (*)")
        if path:
            self._set_overlay_image(path)

    # ------------------------------------------------------------------ Add PNG (multi)
    def _get_add_png_effect(self):
        return self.loader.instances.get("add_png") or self.loader.instances.get("transform_png")

    def _get_selected_add_png_item(self):
        eff = self._get_add_png_effect()
        item_id = getattr(self, "_selected_add_png_id", None)
        if eff is None or not item_id or not hasattr(eff, "get_png"):
            return None
        return eff.get_png(item_id)

    def _sync_add_png_settings(self, persist=True):
        """Persist current Add PNG list + per-PNG settings."""
        eff = self._get_add_png_effect()
        items = []
        for meta in getattr(self, "add_png_items", []):
            item_id = meta.get("id")
            path = meta.get("path")
            if not item_id or not path or eff is None or not hasattr(eff, "get_png"):
                continue
            it = eff.get_png(item_id)
            if it is None:
                continue
            items.append({
                "path": path,
                "size_pct": int(round(float(it.get("size_scale", 1.0)) * 100)),
                "anchor_mode": str(it.get("anchor_mode", "auto")),
                "offset_x": int(round(float(it.get("manual_offset", (0, 0))[0]))),
                "offset_y": int(round(float(it.get("manual_offset", (0, 0))[1]))),
            })
        self.settings["add_pngs"] = items
        if persist:
            self._save_settings()

    def _select_add_png(self, item_id):
        self._selected_add_png_id = item_id
        if hasattr(self, "state") and isinstance(self.state, dict):
            self.state["selected_add_png_id"] = item_id
        self._refresh_add_png_list_ui()
        self._sync_add_png_controls_from_selection()

    def _sync_add_png_controls_from_selection(self):
        item = self._get_selected_add_png_item()
        # block signals while syncing
        widgets = [
            getattr(self, "transform_size_slider", None),
            getattr(self, "transform_size_spin", None),
            getattr(self, "transform_offset_x_spin", None),
            getattr(self, "transform_offset_y_spin", None),
            getattr(self, "transform_anchor_combo", None),
        ]
        for w in widgets:
            if w is not None:
                w.blockSignals(True)
        try:
            if item is None:
                if getattr(self, "transform_size_slider", None): self.transform_size_slider.setValue(100)
                if getattr(self, "transform_size_spin", None): self.transform_size_spin.setValue(100)
                if getattr(self, "transform_offset_x_spin", None): self.transform_offset_x_spin.setValue(0)
                if getattr(self, "transform_offset_y_spin", None): self.transform_offset_y_spin.setValue(0)
                if getattr(self, "transform_anchor_combo", None):
                    idx = self.transform_anchor_combo.findData("auto")
                    if idx >= 0: self.transform_anchor_combo.setCurrentIndex(idx)
                if getattr(self, "transform_anchor_label", None):
                    self.transform_anchor_label.setText("Anchor: no PNG added")
                return
            pct = max(10, min(300, int(round(float(item.get("size_scale", 1.0)) * 100))))
            if getattr(self, "transform_size_slider", None): self.transform_size_slider.setValue(pct)
            if getattr(self, "transform_size_spin", None): self.transform_size_spin.setValue(pct)
            ox, oy = item.get("manual_offset", (0.0, 0.0))
            if getattr(self, "transform_offset_x_spin", None): self.transform_offset_x_spin.setValue(int(round(float(ox))))
            if getattr(self, "transform_offset_y_spin", None): self.transform_offset_y_spin.setValue(int(round(float(oy))))
            mode = str(item.get("anchor_mode", "auto"))
            if mode not in ("auto", "bottom", "middle", "none"): mode = "auto"
            if getattr(self, "transform_anchor_combo", None):
                idx = self.transform_anchor_combo.findData(mode)
                if idx >= 0: self.transform_anchor_combo.setCurrentIndex(idx)
            if getattr(self, "transform_anchor_label", None):
                self.transform_anchor_label.setText(str(item.get("anchor_status") or "Anchor: ..."))
        finally:
            for w in widgets:
                if w is not None:
                    w.blockSignals(False)

    def _refresh_add_png_list_ui(self):
        container = getattr(self, "add_png_list_container", None)
        layout = getattr(self, "add_png_list_layout", None)
        if container is None or layout is None:
            return
        # clear
        while layout.count():
            child = layout.takeAt(0)
            w = child.widget()
            if w is not None:
                w.deleteLater()
        eff = self._get_add_png_effect()
        items = getattr(self, "add_png_items", [])
        if not items:
            empty = QLabel("No PNGs added yet.")
            empty.setWordWrap(True)
            layout.addWidget(empty)
            return
        for meta in items:
            item_id = meta.get("id")
            path = meta.get("path")
            it = eff.get_png(item_id) if (eff is not None and hasattr(eff, "get_png")) else None
            row = QFrame()
            row_lay = QHBoxLayout(row)
            row_lay.setContentsMargins(4, 4, 4, 4)
            row_lay.setSpacing(8)

            thumb = QLabel()
            thumb.setFixedSize(48, 48)
            thumb.setAlignment(Qt.AlignmentFlag.AlignCenter)
            thumb.setStyleSheet("border: 1px solid #302E31; background: #0A090A;")
            img = it.get("img") if it else None
            if img is not None:
                pix = self._scaled_pixmap(img).scaled(44, 44, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
                thumb.setPixmap(pix)
            else:
                thumb.setText("?")
            row_lay.addWidget(thumb)

            name_btn = QPushButton(self._short_display_name(path))
            name_btn.setCheckable(True)
            name_btn.setChecked(item_id == getattr(self, "_selected_add_png_id", None))
            name_btn.clicked.connect(lambda _c=False, _id=item_id: self._select_add_png(_id))
            name_btn.setMinimumWidth(120)
            row_lay.addWidget(name_btn, 1)

            trash_btn = QPushButton("🗑")
            trash_btn.setToolTip("Remove this PNG")
            trash_btn.setFixedWidth(36)
            trash_btn.clicked.connect(lambda _c=False, _id=item_id: self._remove_add_png(_id))
            self._set_button_icon(trash_btn, "trash")
            row_lay.addWidget(trash_btn)

            # highlight selected
            if item_id == getattr(self, "_selected_add_png_id", None):
                row.setStyleSheet("QFrame { border: 1px solid #888; }")
            layout.addWidget(row)

    def _remove_add_png(self, item_id):
        eff = self._get_add_png_effect()
        if eff is not None and hasattr(eff, "remove_png"):
            eff.remove_png(item_id)
        self.add_png_items = [m for m in getattr(self, "add_png_items", []) if m.get("id") != item_id]
        if getattr(self, "_selected_add_png_id", None) == item_id:
            self._selected_add_png_id = self.add_png_items[-1]["id"] if self.add_png_items else None
            if hasattr(self, "state") and isinstance(self.state, dict):
                self.state["selected_add_png_id"] = self._selected_add_png_id
        self._sync_add_png_settings()
        self._refresh_image_previews()
        self._sync_add_png_controls_from_selection()
        self._log("Removed Add PNG")

    def _set_transform_image(self, path: str, source: str = ""):
        """Add a PNG to the Add PNG list (multi-PNG)."""
        try:
            img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
            if img is None:
                self._log(f"Failed to load PNG: {path}")
                return
            self._remember_upload(path)
            eff = self._get_add_png_effect()
            if eff is None or not hasattr(eff, "add_png"):
                self._log("Add PNG effect not available")
                return
            item_id = eff.add_png(path, img=img)
            if not item_id:
                self._log(f"Failed to add PNG: {path}")
                return
            # default per-PNG settings for newly added item
            eff.set_size_scale(1.0, item_id=item_id)
            eff.set_anchor_mode("auto", item_id=item_id)
            eff.set_manual_offset(0, 0, item_id=item_id)
            self.add_png_items.append({"id": item_id, "path": path})
            self._selected_add_png_id = item_id
            self.transform_path = path
            self._sync_add_png_settings()
            self._refresh_image_previews()
            self._sync_add_png_controls_from_selection()
            self._log(f"Added PNG{source}: {os.path.basename(path)}")
        except Exception as exc:
            self._log(f"Error loading PNG: {exc}")

    def _pick_transform_image(self):
        paths, _filt = QFileDialog.getOpenFileNames(
            self, "Add PNG images", str(Path.home()),
            "Transparent PNG (*.png);;Image files (*.png *.jpg *.jpeg *.bmp *.gif);;All files (*)")
        for path in paths:
            self._set_transform_image(path)

    def _on_transform_size_changed(self, value):
        """Apply selected Add PNG size multiplier (live + saved)."""
        pct = max(10, min(300, int(value)))
        eff = self._get_add_png_effect()
        item_id = getattr(self, "_selected_add_png_id", None)
        if eff is not None and item_id and hasattr(eff, "set_size_scale"):
            eff.set_size_scale(pct / 100.0, item_id=item_id)
        slider = getattr(self, "transform_size_slider", None)
        spin = getattr(self, "transform_size_spin", None)
        for widget in (slider, spin):
            if widget is not None and widget.value() != pct:
                widget.blockSignals(True)
                widget.setValue(pct)
                widget.blockSignals(False)
        self._sync_add_png_settings()
        if item_id:
            self._log(f"Add PNG size set to {pct}%")

    def _on_transform_anchor_changed(self, index):
        """Apply selected Add PNG anchor override (live + saved)."""
        combo = getattr(self, "transform_anchor_combo", None)
        if combo is None:
            return
        mode = combo.itemData(index) if 0 <= index < combo.count() else None
        if mode not in ("auto", "bottom", "middle", "none"):
            mode = "auto"
        eff = self._get_add_png_effect()
        item_id = getattr(self, "_selected_add_png_id", None)
        if eff is not None and item_id and hasattr(eff, "set_anchor_mode"):
            eff.set_anchor_mode(mode, item_id=item_id)
            item = self._get_selected_add_png_item()
            if item is not None:
                if mode == "none":
                    item["anchor_status"] = "Anchor: off (free placement - drag to move/resize)"
                elif mode in ("bottom", "middle"):
                    item["anchor_status"] = f"Anchor: {mode} (manual override)"
                else:
                    item["anchor_status"] = "Anchor: auto"
                label = getattr(self, "transform_anchor_label", None)
                if _widget_alive(label):
                    label.setText(item["anchor_status"])
        self._sync_add_png_settings()
        self._log(f"Add PNG anchor set to {mode}")

    def _on_transform_offset_changed(self, value):
        """Apply manual X/Y offset to selected Add PNG (live + saved)."""
        eff = self._get_add_png_effect()
        item_id = getattr(self, "_selected_add_png_id", None)
        if eff is None or not item_id or not hasattr(eff, "set_manual_offset"):
            return
        x = int(self.transform_offset_x_spin.value())
        y = int(self.transform_offset_y_spin.value())
        eff.set_manual_offset(x, y, item_id=item_id)
        self._sync_add_png_settings()

    def _on_transform_offset_reset(self):
        """Reset manual offset for selected Add PNG to (0, 0)."""
        self.transform_offset_x_spin.blockSignals(True)
        self.transform_offset_y_spin.blockSignals(True)
        self.transform_offset_x_spin.setValue(0)
        self.transform_offset_y_spin.setValue(0)
        self.transform_offset_x_spin.blockSignals(False)
        self.transform_offset_y_spin.blockSignals(False)
        eff = self._get_add_png_effect()
        item_id = getattr(self, "_selected_add_png_id", None)
        if eff is not None and item_id and hasattr(eff, "set_manual_offset"):
            eff.set_manual_offset(0.0, 0.0, item_id=item_id)
            self._sync_add_png_settings()
        self._log("Add PNG position reset to (0, 0)")

    # ------------------------------------------------------------------ Text Overlay handlers

    def _on_text_overlay_text_changed(self, text):
        """Update the overlay text live (saved to settings)."""
        eff = self.loader.instances.get("text_overlay")
        if eff is not None:
            eff.set_text(text)
        self.settings["text_overlay_text"] = text
        self._save_settings()
        self._log(f"Text overlay text: {text!r}")

    def _on_text_overlay_size_changed(self, value):
        """Update the overlay font size live (saved to settings)."""
        eff = self.loader.instances.get("text_overlay")
        if eff is not None:
            eff.set_font_size(int(value))
        self.settings["text_overlay_size"] = int(value)
        self._save_settings()

    def _on_text_overlay_color_picked(self):
        """Open a color picker for the overlay text color."""
        eff = self.loader.instances.get("text_overlay")
        initial = QColor(*self.text_overlay_color)
        color = QColorDialog.getColor(initial, self, "Pick text color")
        if not color.isValid():
            return
        self.text_overlay_color = (color.red(), color.green(), color.blue())
        self.text_overlay_color_btn.setStyleSheet(
            f"background-color: rgb({self.text_overlay_color[0]},"
            f"{self.text_overlay_color[1]},{self.text_overlay_color[2]});")
        if eff is not None:
            eff.set_color(*self.text_overlay_color)
        self.settings["text_overlay_color"] = list(self.text_overlay_color)
        self._save_settings()

    def _on_text_overlay_font_selected(self, index):
        """Map the installed-font dropdown selection to a font family name."""
        family = self.text_overlay_font_combo.itemData(index)
        self._on_text_overlay_font_changed(str(family) if family else "")

    def _on_text_overlay_font_changed(self, family):
        """Update the overlay font family live (saved to settings)."""
        eff = self.loader.instances.get("text_overlay")
        if eff is not None:
            eff.set_font_family(family)
        self.settings["text_overlay_font"] = family
        self._save_settings()

    def _on_text_overlay_bold_changed(self, state):
        """Toggle bold on the overlay font (saved to settings)."""
        bold = bool(state)
        eff = self.loader.instances.get("text_overlay")
        if eff is not None:
            eff.set_bold(bold)
        self.settings["text_overlay_bold"] = bold
        self._save_settings()

    def _on_text_overlay_italic_changed(self, state):
        """Toggle italic on the overlay font (saved to settings)."""
        italic = bool(state)
        eff = self.loader.instances.get("text_overlay")
        if eff is not None:
            eff.set_italic(italic)
        self.settings["text_overlay_italic"] = italic
        self._save_settings()

    def _on_text_overlay_shadow_changed(self, state):
        """Toggle drop shadow on the overlay text (saved to settings)."""
        shadow = bool(state)
        eff = self.loader.instances.get("text_overlay")
        if eff is not None:
            eff.set_shadow(shadow)
        self.settings["text_overlay_shadow"] = shadow
        self._save_settings()

    def _on_text_overlay_align_changed(self, index):
        combo = getattr(self, "text_overlay_align_combo", None)
        align = combo.itemData(index) if combo is not None and 0 <= index < combo.count() else None
        if align not in ("left", "center", "right"):
            align = "left"
        eff = self.loader.instances.get("text_overlay")
        if eff is not None and hasattr(eff, "set_align"):
            eff.set_align(align)
        self.settings["text_overlay_align"] = align
        self._save_settings()

    def _on_text_overlay_offset_changed(self, value):
        """Apply a manual X/Y offset to the text overlay (live + saved)."""
        eff = self.loader.instances.get("text_overlay")
        if eff is None or not hasattr(eff, "set_position"):
            return
        x = int(self.text_overlay_offset_x_spin.value())
        y = int(self.text_overlay_offset_y_spin.value())
        eff.set_position(x, y)
        self.settings["text_overlay_pos_x"] = x
        self.settings["text_overlay_pos_y"] = y
        self._save_settings()

    def _on_text_overlay_offset_reset(self):
        """Reset the text overlay position to (0, 0)."""
        self.text_overlay_offset_x_spin.blockSignals(True)
        self.text_overlay_offset_y_spin.blockSignals(True)
        self.text_overlay_offset_x_spin.setValue(0)
        self.text_overlay_offset_y_spin.setValue(0)
        self.text_overlay_offset_x_spin.blockSignals(False)
        self.text_overlay_offset_y_spin.blockSignals(False)
        eff = self.loader.instances.get("text_overlay")
        if eff is not None and hasattr(eff, "set_position"):
            eff.set_position(0.0, 0.0)
            self.settings["text_overlay_pos_x"] = 0
            self.settings["text_overlay_pos_y"] = 0
            self._save_settings()
        self._log("Text overlay position reset to (0, 0)")

    # ------------------------------------------------------------------ drag to reposition effects on the live preview
    def _preview_pos_to_frame_xy(self, pos):
        """Map a QPointF in preview label coords to original frame coords (x,y) or None."""
        label_size = self.preview_label.size()
        fw, fh = getattr(self, "_last_frame_size", (0, 0))
        if fw <= 0 or fh <= 0 or label_size.width() <= 0 or label_size.height() <= 0:
            return None
        scale = min(label_size.width() / fw, label_size.height() / fh)
        if scale <= 0:
            return None
        disp_w = fw * scale
        disp_h = fh * scale
        off_x = (label_size.width() - disp_w) / 2.0
        off_y = (label_size.height() - disp_h) / 2.0
        x = (pos.x() - off_x) / scale
        y = (pos.y() - off_y) / scale
        if x < 0 or y < 0 or x > fw or y > fh:
            return None
        # Preview may be mirrored for display; map back to frame coordinates.
        if getattr(self, "_preview_mirrored", False):
            x = (fw - 1) - x
        return (x, y)

    def _apply_text_overlay_geometry(self, x, y, size=None):
        """Apply dragged text position/size to the effect, UI spins, and settings."""
        eff = self.loader.instances.get("text_overlay")
        if eff is None:
            return
        if size is not None:
            size = max(4, min(512, int(size)))
            eff.set_font_size(size)
            self.settings["text_overlay_size"] = size
            self.text_overlay_size_spin.blockSignals(True)
            self.text_overlay_size_spin.setValue(size)
            self.text_overlay_size_spin.blockSignals(False)
        eff.set_position(x, y)
        self.settings["text_overlay_pos_x"] = int(round(x))
        self.settings["text_overlay_pos_y"] = int(round(y))
        self.text_overlay_offset_x_spin.blockSignals(True)
        self.text_overlay_offset_y_spin.blockSignals(True)
        self.text_overlay_offset_x_spin.setValue(int(round(x)))
        self.text_overlay_offset_y_spin.setValue(int(round(y)))
        self.text_overlay_offset_x_spin.blockSignals(False)
        self.text_overlay_offset_y_spin.blockSignals(False)
        self._save_settings()

    def eventFilter(self, obj, event):
        """Drag/resize Add PNG items or move/resize Text Overlay on the preview.

        - Trash badges on PNGs always win (remove just that PNG).
        - The selected PNG's 4 corner handles resize that PNG (10%–300%).
        - When text overlay is active, its 4 corner handles resize the text and
          clicking inside the text box moves it.
        - Otherwise the topmost Add PNG under the cursor is dragged (even while
          the text overlay is active, as long as the click is outside its box).
        - Dragging a PNG also selects it in the Add PNG panel.
        """
        if event.type() == QEvent.Type.ToolTip and isinstance(obj, QPushButton):
            QToolTip.showText(obj.mapToGlobal(QPoint(0, obj.height())), obj.toolTip(), obj)
            return True
        preview = getattr(self, "preview_label", None)
        if _widget_alive(preview) and obj is preview:
            et = event.type()
            if et == QEvent.Type.MouseButtonPress and event.button() == Qt.MouseButton.LeftButton:
                self._dragging_effect = None
                self._drag_add_png_id = None
                self._drag_text_corner = None

                frame_pt = self._preview_pos_to_frame_xy(event.position())
                if frame_pt is not None:
                    fx, fy = frame_pt

                    # Trash badge on top-left of a PNG removes just that PNG.
                    for bx0, by0, bx1, by1, item_id in reversed(
                            self.state.get("trash_badges", [])):
                        if bx0 <= fx <= bx1 and by0 <= fy <= by1 and item_id:
                            self._remove_add_png(item_id)
                            event.accept()
                            return True

                    # Selected PNG corner handle -> resize that PNG.
                    for hx0, hy0, hx1, hy1, corner, pid in self.state.get("png_handles", []):
                        if hx0 <= fx <= hx1 and hy0 <= fy <= hy1 and pid:
                            add_eff = self._get_add_png_effect()
                            item = (add_eff.get_png(pid) if add_eff is not None
                                    and hasattr(add_eff, "get_png") else None)
                            if item is not None and item.get("placement"):
                                p = item["placement"]
                                self._dragging_effect = "add_png_resize"
                                self._drag_add_png_id = pid
                                self._drag_text_corner = corner
                                self._drag_start_label_pos = event.position()
                                self._drag_png_start_placement = (
                                    float(p[0]), float(p[1]), float(p[2]), float(p[3]))
                                self._drag_png_start_scale = float(item.get("size_scale", 1.0))
                                off = item.get("manual_offset", (0.0, 0.0))
                                self._drag_png_start_offset = (float(off[0]), float(off[1]))
                                self._drag_png_anchor_point = item.get("_anchor_point")
                                self._select_add_png(pid)
                                self.preview_label.setCursor(
                                    Qt.CursorShape.SizeFDiagCursor
                                    if corner in ("tl", "br")
                                    else Qt.CursorShape.SizeBDiagCursor)
                                event.accept()
                                return True

                    # Text overlay corner handle -> resize text.
                    if bool(self.forced_effects.get("text_overlay", False)):
                        eff = self.loader.instances.get("text_overlay")
                        if eff is not None:
                            for hx0, hy0, hx1, hy1, corner in self.state.get("text_handles", []):
                                if hx0 <= fx <= hx1 and hy0 <= fy <= hy1:
                                    self._dragging_effect = "text_overlay_resize"
                                    self._drag_text_corner = corner
                                    self._drag_text_start_rect = (
                                        getattr(eff, "text_rect", None)
                                        or self.state.get("text_bbox"))
                                    self._drag_text_start_size = int(getattr(eff, "font_size", 32))
                                    self._drag_offset_start = (
                                        float(getattr(eff, "pos_x", 0.0)),
                                        float(getattr(eff, "pos_y", 0.0)))
                                    self.preview_label.setCursor(
                                        Qt.CursorShape.SizeFDiagCursor
                                        if corner in ("tl", "br")
                                        else Qt.CursorShape.SizeBDiagCursor)
                                    event.accept()
                                    return True

                            # Inside the text box -> move text overlay.
                            tb = self.state.get("text_bbox")
                            if tb and tb[0] <= fx <= tb[2] and tb[1] <= fy <= tb[3]:
                                self._dragging_effect = "text_overlay"
                                self._drag_start_label_pos = event.position()
                                self._drag_offset_start = (
                                    float(getattr(eff, "pos_x", 0.0)),
                                    float(getattr(eff, "pos_y", 0.0)))
                                self.preview_label.setCursor(Qt.CursorShape.SizeAllCursor)
                                event.accept()
                                return True

                # Add PNG drag (specific PNG by hit test)
                if bool(self.forced_effects.get("transform_png", False)) or bool(self.forced_effects.get("add_png", False)):
                    eff = self._get_add_png_effect()
                    if eff is not None and frame_pt is not None and hasattr(eff, "hit_test"):
                        item_id = eff.hit_test(frame_pt[0], frame_pt[1])
                        item = eff.get_png(item_id) if item_id and hasattr(eff, "get_png") else None
                        if item is not None and item_id is not None:
                            self._dragging_effect = "add_png"
                            self._drag_add_png_id = item_id
                            self._select_add_png(item_id)
                            ox, oy = item.get("manual_offset", (0.0, 0.0))
                            self._drag_start_label_pos = event.position()
                            self._drag_offset_start = (float(ox), float(oy))
                            p = item.get("placement")
                            self._drag_png_start_placement = (
                                (float(p[0]), float(p[1]), float(p[2]), float(p[3])) if p and len(p) == 4 else None
                            )
                            self.preview_label.setCursor(Qt.CursorShape.SizeAllCursor)
                            event.accept()
                            return True
                return super().eventFilter(obj, event)

            elif et == QEvent.Type.MouseMove:
                cur = event.position()
                label_size = self.preview_label.size()
                fw, fh = getattr(self, "_last_frame_size", (0, 0))
                scale = 0.0
                if fw > 0 and fh > 0 and label_size.width() > 0 and label_size.height() > 0:
                    scale = min(label_size.width() / fw, label_size.height() / fh)

                if self._dragging_effect is None:
                    # Cursor feedback over PNG/text handles and text box.
                    if scale > 0:
                        frame_pt = self._preview_pos_to_frame_xy(cur)
                        if frame_pt is not None:
                            fx, fy = frame_pt
                            handle = next(
                                (c for x0, y0, x1, y1, c, *_ in self.state.get("png_handles", [])
                                 if x0 <= fx <= x1 and y0 <= fy <= y1), None)
                            if handle is None:
                                handle = next(
                                    (c for x0, y0, x1, y1, c in self.state.get("text_handles", [])
                                     if x0 <= fx <= x1 and y0 <= fy <= y1), None)
                            if handle:
                                self.preview_label.setCursor(
                                    Qt.CursorShape.SizeFDiagCursor
                                    if handle in ("tl", "br")
                                    else Qt.CursorShape.SizeBDiagCursor)
                            else:
                                tb = self.state.get("text_bbox")
                                if (self.forced_effects.get("text_overlay", False)
                                        and tb and tb[0] <= fx <= tb[2] and tb[1] <= fy <= tb[3]):
                                    self.preview_label.setCursor(Qt.CursorShape.SizeAllCursor)
                                else:
                                    self.preview_label.setCursor(Qt.CursorShape.ArrowCursor)
                    return super().eventFilter(obj, event)

                start = self._drag_start_label_pos
                dx_label = cur.x() - start.x()
                dy_label = cur.y() - start.y()
                dx_frame = dx_label / scale if scale > 0 else 0.0
                dy_frame = dy_label / scale if scale > 0 else 0.0
                # Preview display may be horizontally mirrored; invert X delta so
                # dragging follows the cursor in frame coordinates.
                if getattr(self, "_preview_mirrored", False):
                    dx_frame = -dx_frame

                if self._dragging_effect == "add_png_resize":
                    p0 = self._drag_png_start_placement
                    corner = self._drag_text_corner
                    item_id = getattr(self, "_drag_add_png_id", None)
                    add_eff = self._get_add_png_effect()
                    start_scale = float(self._drag_png_start_scale)
                    if p0 and corner and item_id and add_eff is not None:
                        tx0, ty0, tw0, th0 = p0
                        start_w, start_h = max(1, tw0), max(1, th0)
                        ax, ay = {"tl": (tx0 + tw0, ty0 + th0),
                                  "tr": (tx0, ty0 + th0),
                                  "bl": (tx0 + tw0, ty0),
                                  "br": (tx0, ty0)}[corner]
                        frame_pt = self._preview_pos_to_frame_xy(cur)
                        if frame_pt is not None:
                            s_w = abs(frame_pt[0] - ax) / start_w
                            s_h = abs(frame_pt[1] - ay) / start_h
                            raw_ratio = max(0.05, min(20.0, max(s_w, s_h)))
                        else:
                            raw_ratio = max(0.05, min(20.0, 1.0 + (dx_frame + dy_frame) /
                                                      (start_w + start_h)))
                        new_scale = max(0.10, min(3.0, start_scale * raw_ratio))
                        ratio = new_scale / start_scale
                        new_w, new_h = start_w * ratio, start_h * ratio
                        if corner == "tl":
                            ntx, nty = ax - new_w, ay - new_h
                        elif corner == "tr":
                            ntx, nty = ax, ay - new_h
                        elif corner == "bl":
                            ntx, nty = ax - new_w, ay
                        else:
                            ntx, nty = ax, ay
                        # Auto placement scales around the item's anchor point;
                        # compensate manual_offset so the opposite corner stays put.
                        ap = self._drag_png_anchor_point or (tx0 + tw0 / 2.0, ty0 + th0 / 2.0)
                        sox, soy = self._drag_png_start_offset
                        auto_x = ap[0] + ((tx0 - sox) - ap[0]) * ratio
                        auto_y = ap[1] + ((ty0 - soy) - ap[1]) * ratio
                        new_ox, new_oy = ntx - auto_x, nty - auto_y
                        new_placement = (ntx, nty, new_w, new_h)
                        if hasattr(add_eff, "set_size_and_offset"):
                            try:
                                add_eff.set_size_and_offset(new_scale, new_ox, new_oy, item_id=item_id, placement=new_placement)
                            except TypeError:
                                add_eff.set_size_and_offset(new_scale, new_ox, new_oy, item_id=item_id)
                        else:
                            add_eff.set_size_scale(new_scale, item_id=item_id)
                            add_eff.set_manual_offset(new_ox, new_oy, item_id=item_id)
                        pct = max(10, min(300, int(round(new_scale * 100))))
                        for widget in (getattr(self, "transform_size_slider", None),
                                       getattr(self, "transform_size_spin", None)):
                            if widget is not None:
                                widget.blockSignals(True)
                                widget.setValue(pct)
                                widget.blockSignals(False)
                        for widget, val in ((getattr(self, "transform_offset_x_spin", None), new_ox),
                                            (getattr(self, "transform_offset_y_spin", None), new_oy)):
                            if widget is not None:
                                widget.blockSignals(True)
                                widget.setValue(int(round(val)))
                                widget.blockSignals(False)
                        self._sync_add_png_settings(persist=False)
                    event.accept()
                    return True

                if self._dragging_effect == "text_overlay_resize":
                    start_rect = self._drag_text_start_rect
                    start_size = self._drag_text_start_size
                    corner = self._drag_text_corner
                    if start_rect and corner:
                        rx0, ry0, rx1, ry1 = start_rect
                        start_w, start_h = max(1, rx1 - rx0), max(1, ry1 - ry0)
                        ax, ay = {"tl": (rx1, ry1), "tr": (rx0, ry1),
                                  "bl": (rx1, ry0), "br": (rx0, ry0)}[corner]
                        frame_pt = self._preview_pos_to_frame_xy(cur)
                        if frame_pt is not None:
                            s_w = abs(frame_pt[0] - ax) / start_w
                            s_h = abs(frame_pt[1] - ay) / start_h
                            ratio = max(0.05, min(20.0, max(s_w, s_h)))
                        else:
                            ratio = max(0.05, min(20.0, 1.0 + (dx_frame + dy_frame) /
                                                  (start_w + start_h)))
                        new_size = max(4, min(512, int(round(start_size * ratio))))
                        actual_ratio = new_size / float(start_size)
                        new_w, new_h = start_w * actual_ratio, start_h * actual_ratio
                        if corner == "tl":
                            nx, ny = ax - new_w, ay - new_h
                        elif corner == "tr":
                            nx, ny = ax, ay - new_h
                        elif corner == "bl":
                            nx, ny = ax - new_w, ay
                        else:
                            nx, ny = ax, ay
                        self._apply_text_overlay_geometry(nx, ny, size=new_size)
                    event.accept()
                    return True

                new_x = self._drag_offset_start[0] + dx_frame
                new_y = self._drag_offset_start[1] + dy_frame

                if self._dragging_effect == "text_overlay":
                    self._apply_text_overlay_geometry(new_x, new_y)
                elif self._dragging_effect == "add_png":
                    eff = self._get_add_png_effect()
                    item_id = getattr(self, "_drag_add_png_id", None)
                    if eff is not None and item_id and hasattr(eff, "set_manual_offset"):
                        item = eff.get_png(item_id) if hasattr(eff, "get_png") else None
                        base_p = getattr(self, "_drag_png_start_placement", None)
                        if (item is not None and base_p and len(base_p) == 4
                                and hasattr(eff, "set_size_and_offset")):
                            new_placement = (float(base_p[0]) + dx_frame, float(base_p[1]) + dy_frame,
                                             float(base_p[2]), float(base_p[3]))
                            try:
                                eff.set_size_and_offset(item.get("size_scale", 1.0), new_x, new_y,
                                                        item_id=item_id, placement=new_placement)
                            except TypeError:
                                eff.set_manual_offset(new_x, new_y, item_id=item_id)
                        else:
                            eff.set_manual_offset(new_x, new_y, item_id=item_id)
                        # sync controls if dragging selected
                        if item_id == getattr(self, "_selected_add_png_id", None):
                            self.transform_offset_x_spin.blockSignals(True)
                            self.transform_offset_y_spin.blockSignals(True)
                            self.transform_offset_x_spin.setValue(int(new_x))
                            self.transform_offset_y_spin.setValue(int(new_y))
                            self.transform_offset_x_spin.blockSignals(False)
                            self.transform_offset_y_spin.blockSignals(False)
                        self._sync_add_png_settings(persist=False)
                event.accept()
                return True

            elif et == QEvent.Type.MouseButtonRelease and event.button() == Qt.MouseButton.LeftButton:
                if self._dragging_effect is not None:
                    was_png_drag = self._dragging_effect in ("add_png", "add_png_resize")
                    self._dragging_effect = None
                    self._drag_add_png_id = None
                    self._drag_text_corner = None
                    self._drag_png_start_placement = None
                    self.preview_label.setCursor(Qt.CursorShape.ArrowCursor)
                    if was_png_drag:
                        self._sync_add_png_settings(persist=True)
                    event.accept()
                    return True
        return super().eventFilter(obj, event)

    def _on_fade_changed(self, value):
        self._set_fade(float(value), source="studio")

    def _on_camera_changed(self, _index):
        data = self.cam_combo.currentData()
        try:
            cam_idx = int(data)
        except Exception:
            return
        if cam_idx < 0:
            return
        self.settings["camera_index"] = cam_idx
        self.state["camera_index"] = cam_idx
        self._save_settings()

    def _on_pixel_size_changed(self, text):
        """Update face_pixelate block size live (not saved to settings)."""
        try:
            size = int(text)
        except ValueError:
            return
        eff = self.loader.instances.get("face_pixelate")
        if eff is not None:
            eff.cell_size = size
        self._log(f"Face pixelate block size set to {size}")

    def _on_transform_fade_changed(self, value):
        """Apply Add PNG fade (independent of shared overlays)."""
        val = max(0.0, float(value))
        self.settings["add_png_fade_seconds"] = val
        self.settings["transform_fade_seconds"] = val  # keep legacy key in sync
        self._save_settings()
        eff = self._get_add_png_effect()
        if eff is not None and hasattr(eff, "fade_seconds"):
            eff.fade_seconds = val
        self._log(f"Add PNG fade seconds set to {val}")

    def _set_fade(self, val: float, source: str = "studio"):
        val = max(0.0, float(val))
        self.settings["fade_seconds"] = val
        self._save_settings()
        # Shared overlay fade only — Transform PNG has its own control now.
        for eff_name in ("face_overlay", "full_overlay"):
            eff = self.loader.instances.get(eff_name)
            if eff is not None and hasattr(eff, "fade_seconds"):
                eff.fade_seconds = val
        # keep both spins in sync without recursing
        other = self.fade_spin_settings if source == "studio" else getattr(self, "fade_spin", None)
        if other is not None and abs(other.value() - val) > 1e-9:
            other.blockSignals(True)
            other.setValue(val)
            other.blockSignals(False)
        self._log(f"Fade seconds set to {val}")

    def _refresh_background_preview(self, img):
        """Repaint the captured-background preview box."""
        label = getattr(self, "background_preview_label", None)
        caption = getattr(self, "background_caption", None)
        if not _widget_alive(label):
            return
        scaled = (self._og_scaled_pixmap(img)
                  if str(self.settings.get("ui_mode", "New")).lower() == "classic"
                  else self._scaled_pixmap(img))
        if img is None:
            label.clear()
            if _widget_alive(caption):
                caption.setText("No background")
            label.setToolTip("No background captured")
            return
        label.setPixmap(scaled)
        text = f"BG {img.shape[1]}x{img.shape[0]}"
        if _widget_alive(caption):
            caption.setText(text)
        label.setToolTip(text)

    def _request_bg_capture(self):
        if self.state["background"] is not None:
            if not self._ask_popup("Recapture?", "Overwrite existing background? (the old one will be gone gone)"):
                return
        self.state["bg_state"] = "countdown"
        self.state["bg_phase_start"] = time.monotonic()
        self._log("Background recapture started (step out of frame).")

    # drag-&-drop overlay image onto the window
    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
        else:
            event.ignore()

    def dropEvent(self, event):
        urls = event.mimeData().urls()
        if urls:
            path = urls[0].toLocalFile()
            if path:
                self._set_overlay_image(path, source=" (drag-drop)")
            event.acceptProposedAction()
        else:
            event.ignore()

    # ------------------------------------------------------------------ worker control

    def _start(self):
        if self._running:
            return
        if not self.available_cameras:
            self._log("No camera found. Plug in a webcam and press Refresh Cameras.")
            return
        cam_idx = self.cam_combo.currentData()
        if cam_idx is None or int(cam_idx) < 0:
            self._log("No camera available to start.")
            return

        # snapshot settings for this run
        self.settings["camera_index"] = int(cam_idx)
        self.settings["width"] = int(self.settings["width"])
        self.settings["height"] = int(self.settings["height"])
        self.settings["fps"] = int(self.settings["fps"])
        self.settings["vcam_device"] = self.vcam_edit.text().strip() or platform_layer.default_vcam_device()
        self._save_settings()

        self.state["camera_index"] = int(cam_idx)
        self.state["width"] = int(self.settings["width"])
        self.state["height"] = int(self.settings["height"])
        self.state["fps"] = int(self.settings["fps"])
        self.state["vcam_device"] = str(self.settings["vcam_device"])
        self.state["stop_event"] = threading.Event()

        self.worker = CarpWorker(self.state)
        self.worker.log_signal.connect(self._append_log_ui)
        self.worker.effect_sound_triggered.connect(self._on_effect_sound)
        self.worker_thread = QThread(self)
        self.worker.moveToThread(self.worker_thread)
        self.worker_thread.started.connect(self.worker.run)
        self.worker.finished_signal.connect(self._on_worker_finished)
        self.worker_thread.start()
        self._running = True
        self.start_btn.setEnabled(False)
        self.stop_btn.setEnabled(True)
        self.cam_combo.setEnabled(False)
        if hasattr(self, 'refresh_cam_btn'):
            self.refresh_cam_btn.setEnabled(False)
        self._sync_run_switch()
        self._log(f"Started camera {platform_layer.camera_label(int(cam_idx))}.")

    def _toggle_preview_flip(self, checked):
        self._preview_mirrored = bool(checked)
        self.settings["preview_mirrored"] = self._preview_mirrored
        self._save_settings()
        if hasattr(self, "flip_preview_btn"):
            self.flip_preview_btn.setText(f"Flip: {'ON' if checked else 'OFF'}")
        self._log(f"Preview mirror: {'ON' if checked else 'OFF'}")

    def _toggle_preview_flip_shortcut(self):
        if hasattr(self, "flip_preview_btn"):
            self.flip_preview_btn.setChecked(not self.flip_preview_btn.isChecked())
        else:
            self._toggle_preview_flip(not self._preview_mirrored)

    def _open_screenshots_folder(self):
        shots_dir = os.path.join(HERE, "screenshots")
        os.makedirs(shots_dir, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(shots_dir))
        self._log(f"Opened screenshots folder: {shots_dir}")

    def _panic_stop(self):
        _stop_all_sounds()
        if self._running:
            self._log("Panic stop: stopping camera and sounds.")
            self._stop(immediate=True)
        else:
            self._log("Stopped all sounds.")

    def _save_screenshot(self):
        st = self.state
        with st["frame_lock"]:
            frame = st.get("latest_preview")
            frame_copy = None if frame is None else frame.copy()
        if frame_copy is None:
            self._log("No frame to screenshot yet. Press Start first.")
            return

        shots_dir = os.path.join(HERE, "screenshots")
        os.makedirs(shots_dir, exist_ok=True)
        name = time.strftime("carp_%Y-%m-%d_%H-%M-%S.png")
        out_path = os.path.join(shots_dir, name)

        ok = cv2.imwrite(out_path, frame_copy)
        if ok:
            self._log(f"Screenshot saved: {out_path}")
        else:
            self._log("Could not save screenshot (idk why).")

    def _finish_stop(self):
        """Actually shut down the capture worker and clear the frozen frame."""
        self._stop_pending = False
        self._stop_fade_done_time = 0.0
        self.state["stop_event"].set()
        self._running = False
        st = self.state
        with st["frame_lock"]:
            st["latest_preview"] = None
            st["latest_output"] = None
        self._last_shown_counter = st["frame_counter"]
        self._frame_pixmap = None
        self._show_preview_placeholder()

    def _on_stop_clicked(self, *_args):
        """Slot for the Stop button: ignore QPushButton.clicked's checked bool."""
        self._stop(immediate=False)

    def _stop(self, immediate: bool = False):
        """Fade the splash in over the live feed first; camera stops 0.5s after fade completes."""
        if not self._running:
            return
        if immediate:
            self._finish_stop()
            return
        if getattr(self, "_stop_pending", False):
            return
        self._stop_pending = True
        self._stop_fade_done_time = 0.0
        self.stop_btn.setEnabled(False)
        self._show_preview_placeholder()  # 2s fade-in starts here

    def _refresh_cameras(self):
        if self._running:
            self._log("Stop the camera first, then refresh the camera list.")
            return
        current = self.cam_combo.currentData()
        try:
            current = int(current) if current is not None else None
        except Exception:
            current = None

        self.available_cameras = platform_layer.find_cameras()
        if current is not None and current in self.available_cameras:
            self.available_cameras = [current] + [c for c in self.available_cameras if c != current]

        self.cam_combo.blockSignals(True)
        self.cam_combo.clear()
        for c in self.available_cameras:
            self.cam_combo.addItem(platform_layer.camera_label(c), c)
        if not self.available_cameras:
            self.cam_combo.addItem("(no cameras found)", -1)

        idx = self.cam_combo.findData(current)
        if idx >= 0:
            self.cam_combo.setCurrentIndex(idx)
        elif self.cam_combo.count() > 0:
            self.cam_combo.setCurrentIndex(0)
        self.cam_combo.blockSignals(False)

        if self.available_cameras:
            names = ", ".join(platform_layer.camera_label(c) for c in self.available_cameras)
            self._log(f"Cameras found: {names}")
        else:
            self._log("No cameras found. Plug one in and try Refresh.")

    def _sync_run_switch(self, *_):
        for attr, on in (("start_btn", self._running), ("stop_btn", not self._running)):
            btn = getattr(self, attr, None)
            if _widget_alive(btn):
                btn.setChecked(on)

    def _on_worker_finished(self):
        if self.worker_thread is not None:
            self.worker_thread.quit()
            self.worker_thread.wait(3000)
            self.worker_thread = None
        self.worker = None
        self._running = False
        self._stop_pending = False
        st = self.state
        with st["frame_lock"]:
            st["latest_preview"] = None
            st["latest_output"] = None
        self._last_shown_counter = st["frame_counter"]
        self._frame_pixmap = None
        for attr, enabled in (("start_btn", True), ("stop_btn", False),
                              ("cam_combo", True), ("refresh_cam_btn", True)):
            widget = getattr(self, attr, None)
            if _widget_alive(widget):
                widget.setEnabled(enabled)
        self._sync_run_switch()
        self._show_preview_placeholder()

    # ------------------------------------------------------------------ preview splash / fade

    def _set_splash_target(self, target: float):
        if abs(target - getattr(self, "_splash_target", 1.0)) < 1e-6:
            return
        self._splash_anim_from = getattr(self, "_splash_opacity", 1.0)
        self._splash_target = float(target)
        self._splash_anim_start = time.monotonic()

    def _tick_splash_opacity(self) -> bool:
        opacity = getattr(self, "_splash_opacity", 1.0)
        target = getattr(self, "_splash_target", 1.0)
        if abs(opacity - target) < 1e-6:
            return False
        dur = max(0.01, float(getattr(self, "_splash_duration", 0.45)))
        t = min(1.0, (time.monotonic() - getattr(self, "_splash_anim_start", 0.0)) / dur)
        eased = t * t * (3.0 - 2.0 * t)  # smoothstep
        anim_from = getattr(self, "_splash_anim_from", opacity)
        self._splash_opacity = anim_from + (target - anim_from) * eased
        if t >= 1.0:
            self._splash_opacity = target
        return True

    def _composite_preview(self):
        """Draw live frame + CARP splash blended by _splash_opacity."""
        preview = getattr(self, "preview_label", None)
        if not _widget_alive(preview):
            return
        size = preview.size()
        if size.width() <= 0 or size.height() <= 0:
            return
        if getattr(self, "_splash_cap", None) is None:
            splash_path = os.path.join(HERE, "Pics", "Preview1.mp4")
            cap = cv2.VideoCapture(splash_path) if os.path.exists(splash_path) else None
            self._splash_cap = cap
            self._splash_cap_size = None
            self._splash_video_last_time = 0.0
            self._splash_scaled = None
            self._placeholder_size = None

        cap = self._splash_cap
        splash = None
        if cap is not None and cap.isOpened():
            # read next frame, loop when exhausted
            ret, vid_frame = cap.read()
            if not ret:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ret, vid_frame = cap.read()
            if ret:
                rgb = cv2.cvtColor(vid_frame, cv2.COLOR_BGR2RGB)
                h, w = rgb.shape[:2]
                img = QImage(rgb.data, w, h, w * 3, QImage.Format.Format_RGB888).copy()
                splash = QPixmap.fromImage(img)
                self._splash_pixmap = splash
            else:
                splash = getattr(self, "_splash_pixmap", QPixmap())
        else:
            splash = getattr(self, "_splash_pixmap", QPixmap())

        opacity = getattr(self, "_splash_opacity", 1.0)
        frame = getattr(self, "_frame_pixmap", None)

        # Always re-scale the fresh frame
        cur_size = (size.width(), size.height())
        self._placeholder_size = cur_size
        splash_scaled = (splash.scaled(size, Qt.AspectRatioMode.KeepAspectRatio,
                                       Qt.TransformationMode.SmoothTransformation)
                         if (splash is not None and not splash.isNull()) else QPixmap())
        self._splash_scaled = splash_scaled

        has_frame = frame is not None and not frame.isNull()
        if opacity >= 1.0:
            if not splash_scaled.isNull():
                preview.setPixmap(splash_scaled)
            else:
                preview.setText("")
            return
        if opacity <= 0.0:
            if has_frame:
                preview.setPixmap(frame)
            else:
                out = QPixmap(size)
                out.fill(QColor("#0A090A"))
                preview.setPixmap(out)
            return

        # True crossfade: result = splash * opacity + frame * (1 - opacity).
        out = QPixmap(size)
        out.fill(QColor("#0A090A"))
        painter = QPainter(out)
        if not splash_scaled.isNull():
            painter.setOpacity(opacity)
            px = (size.width() - splash_scaled.width()) // 2
            py = (size.height() - splash_scaled.height()) // 2
            painter.drawPixmap(px, py, splash_scaled)
        if has_frame:
            painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_Plus)
            painter.setOpacity(1.0 - opacity)
            fx = (size.width() - frame.width()) // 2
            fy = (size.height() - frame.height()) // 2
            painter.drawPixmap(fx, fy, frame)
        painter.end()
        preview.setPixmap(out)

    def _show_preview_placeholder(self):
        """Fade the CARP splash art back in (used at startup and on stop)."""
        self._set_splash_target(1.0)
        self._showing_placeholder = True
        self._composite_preview()

    # ------------------------------------------------------------------ UI poll (33 ms)

    def _poll_ui(self):
        _prune_sound_procs()
        preview = getattr(self, "preview_label", None)
        st = self.state
        with st["frame_lock"]:
            frame = st["latest_preview"]
            counter = st["frame_counter"]
            frame_copy = None if frame is None else frame.copy()
        resized = False
        if _widget_alive(preview):
            size = preview.size()
            if size.width() > 0 and size.height() > 0 and (size.width(), size.height()) != getattr(self, "_placeholder_size", (0, 0)):
                resized = True
        frame_changed = False
        if (self._running and frame_copy is not None and counter != self._last_shown_counter
                and _widget_alive(preview)):
            frame_changed = True
            self._last_shown_counter = counter
            self._showing_placeholder = False
            if getattr(self, "_preview_mirrored", False):
                frame_copy = cv2.flip(frame_copy, 1)
            rgb = cv2.cvtColor(frame_copy, cv2.COLOR_BGR2RGB)
            h, w = rgb.shape[:2]
            self._last_frame_size = (w, h)
            img = QImage(rgb.data, w, h, w * 3, QImage.Format.Format_RGB888).copy()
            pix = QPixmap.fromImage(img)
            label_size = preview.size()
            if label_size.width() > 0 and label_size.height() > 0:
                pix = pix.scaled(label_size, Qt.AspectRatioMode.KeepAspectRatio,
                                 Qt.TransformationMode.SmoothTransformation)
            self._frame_pixmap = pix
            # Dissolve the splash into the live frame once video is actually flowing,
            # unless we're in the middle of fading it back in before stopping.
            if (not getattr(self, "_stop_pending", False)
                    and getattr(self, "_splash_target", 1.0) > 0.0):
                self._set_splash_target(0.0)
        # Advance the idle splash video one frame on every poll tick so it
        # actually plays (not a still image).
        splash_changed = False
        cap = getattr(self, "_splash_cap", None)
        if cap is not None and cap.isOpened():
            splash_changed = True

        animating = self._tick_splash_opacity()
        if _widget_alive(preview) and (resized or animating or frame_changed or splash_changed):
            self._composite_preview()
        if getattr(self, "_stop_pending", False):
            if (self._splash_opacity >= getattr(self, "_splash_target", 1.0) - 1e-6
                    and getattr(self, "_stop_fade_done_time", 0.0) == 0.0):
                self._stop_fade_done_time = time.monotonic()
            if getattr(self, "_stop_fade_done_time", 0.0) > 0.0:
                if time.monotonic() - self._stop_fade_done_time >= 0.5:
                    self._finish_stop()

        bg_status = getattr(self, "bg_status_label", None)
        if _widget_alive(bg_status):
            text = st.get("bg_status", "Background: not captured")
            if bg_status.text() != text:
                bg_status.setText(text)

        # Background preview: repaint only when the captured snapshot changes.
        if _widget_alive(getattr(self, "background_preview_label", None)):
            bg_img = st.get("background")
            bg_id = id(bg_img) if bg_img is not None else None
            if bg_id != getattr(self, "_bg_preview_id", None):
                self._bg_preview_id = bg_id
                self._refresh_background_preview(bg_img)

        # Transform PNG anchor indicator. Auto: no frame-edge contact =
        # standing -> bottom; any contact = sitting -> middle. Manual
        # override wins. Prefer the worker-published status.
        anchor_label = getattr(self, "transform_anchor_label", None)
        if _widget_alive(anchor_label):
            text = st.get("transform_status") or ""
            if not text:
                try:
                    _tx = self._get_add_png_effect()
                    text = getattr(_tx, "anchor_status", None) if _tx is not None else None
                except Exception:
                    text = None
            if text and anchor_label.text() != text:
                anchor_label.setText(text)

        # sync toggle button labels with forced_effects (also covers API toggles)
        for name, btn in list(self._toggle_buttons.items()) + getattr(self, "_extra_toggles", []):
            if not _widget_alive(btn):
                continue
            on = bool(self.forced_effects.get(name, False))
            if name == "transform_png":
                on = on or bool(self.forced_effects.get("add_png", False))
            btn.setCheckable(True)
            btn.setChecked(on)
            text = f"{self.TOGGLE_LABELS[name]}: {'ON' if on else 'OFF'}"
            if btn.text() != text:
                btn.setText(text)

        # gesture tab indicators
        for g, item in list(self._gesture_status_items.items()):
            if item is None:
                continue
            try:
                if sip.isdeleted(item):
                    continue
            except Exception:
                pass
            binding = self.bindings.get(g, {})
            mode = binding.get("mode", "hold")
            if mode == "hold":
                active = bool(st["gesture_state"].get(g, {}).get("pressed", False))
            else:
                active = bool(st["effect_toggles"].get(g, False))
            new_text = "●" if active else "○"
            if item.text() != new_text:
                item.setText(new_text)
                item.setForeground(QColor("#2ecc71" if active else "#999999"))

        self._update_status_bar()

    # ------------------------------------------------------------------ HTTP API

    def start_http_api(self):
        from ui.api_server import start_http_api_server
        start_http_api_server(self)
