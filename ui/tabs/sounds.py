"""Sounds and Assign tabs."""

import os
import json
from pathlib import Path

from pipeline import platform as platform_layer
from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QLabel, QPushButton, QComboBox,
    QTableWidget, QTableWidgetItem, QFileDialog, QGridLayout, QScrollArea, QHeaderView,
    QSizePolicy,
)
from PyQt6.QtCore import Qt

from ui.settings_store import SOUNDS_FILE, ALERT_SOUND
from ui.sound_player import _play_sound_file, _stop_all_sounds


class SoundsTabMixin:
    def _load_sounds(self):
        self.sounds = {}
        try:
            if os.path.exists(SOUNDS_FILE):
                with open(SOUNDS_FILE, "r", encoding="utf-8") as f:
                    raw = json.load(f)
                mapping = raw.get("sounds", raw) if isinstance(raw, dict) else {}
                if isinstance(mapping, dict):
                    self.sounds = {str(k): str(v) for k, v in mapping.items()
                                   if isinstance(v, str)}
                saved_assignments = raw.get("effect_sounds", {}) if isinstance(raw, dict) else {}
                if isinstance(saved_assignments, dict):
                    for name, sound_name in saved_assignments.items():
                        self.effect_sounds[str(name)] = (
                            str(sound_name) if sound_name in self.sounds else None)
        except Exception:
            self.sounds = {}
        for b in self.bindings.values():
            if b.get("sound") not in self.sounds:
                b["sound"] = None
        for name in self.effect_names:
            if name not in self.effect_sounds:
                self.effect_sounds[name] = None
        for name in list(self.effect_sounds):
            if self.effect_sounds[name] not in self.sounds:
                self.effect_sounds[name] = None

    def _save_sounds(self):
        try:
            payload = {
                "version": 1,
                "sounds": self.sounds,
                "effect_sounds": self.effect_sounds,
            }
            with open(SOUNDS_FILE, "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2)
        except Exception as exc:
            self._log(f"Failed to save sounds.json: {exc}")

    def _add_sound_file(self, path: str):
        name = Path(path).stem
        self.sounds[name] = path
        self._save_sounds()
        self._rebuild_soundboard()
        self._rebuild_gesture_rows()
        self._rebuild_effect_sound_rows()
        self._log(f"Sound added: {name} ({path})")

    def _play_sound_by_name(self, name):
        path = self.sounds.get(name)
        if path and _play_sound_file(path):
            self._log(f"Playing sound: {name}")
        elif path:
            self._log(f"Could not play sound: {name}")

    def _play_alert(self):
        # little alert sound for popups (my friend said it was funny)
        try:
            sound = ALERT_SOUND
            # winsound only speaks WAV; Windows builds carry a twin file.
            if platform_layer.IS_WINDOWS and sound.lower().endswith(".mp3"):
                wav = os.path.splitext(sound)[0] + ".wav"
                if os.path.exists(wav):
                    sound = wav
            if os.path.exists(sound):
                _play_sound_file(sound)
        except Exception:
            pass

    def _on_effect_sound(self, effect_name: str):
        sound_name = self.effect_sounds.get(effect_name)
        if sound_name:
            self._play_sound_by_name(sound_name)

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
