"""Debug and Extensions tabs."""

import os
from pathlib import Path
from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QTextEdit, QFileDialog, QListWidget, QListWidgetItem, QMessageBox,
)
from PyQt6.QtCore import Qt

from app.config import (
    EFFECTS_DIR,
)
from ui.settings_store import API_PORT
from ui.common import _widget_alive


class DebugTabMixin:
    def _log(self, message: str):
        print(message, flush=True)
        self.log_signal.emit(message)

    def _append_log_ui(self, message: str):
        status = getattr(self, "status_text", None)
        if _widget_alive(status):
            status.append(message)

    def _append_api_ui(self, message: str):
        api_log = getattr(self, "api_log", None)
        if _widget_alive(api_log):
            api_log.append(message)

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
            if name.endswith(".py") and not name.startswith("_") and name != "base.py":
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
