"""Main Qt window / UI composition.

Ownership (split plan): Person B (UI/settings) owns UI/tabs/controls.
Person A owns camera_worker.py; Person C owns air_draw/gestures/effects.
app_qt.py is the thin entrypoint/composition root.
"""
from __future__ import annotations

import os
import sys
import time
import threading
import json
import copy
from pathlib import Path
import urllib.parse

from pipeline import platform as platform_layer

import cv2
import numpy as np

import mediapipe as mp
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.vision import (
    HandLandmarker, HandLandmarkerOptions,
    ImageSegmenter, ImageSegmenterOptions,
    FaceDetector, FaceDetectorOptions,
)
from mediapipe.tasks.python.core.base_options import BaseOptions
import pyvirtualcam

from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QPushButton, QComboBox, QLineEdit, QTextEdit, QTabWidget,
    QTableWidget, QTableWidgetItem, QFileDialog, QFrame, QGridLayout,
    QListWidget, QListWidgetItem, QScrollArea, QCheckBox, QTabBar, QStyle, QStyleOptionTab, QToolTip, QButtonGroup,
    QDoubleSpinBox, QSpinBox, QSlider, QColorDialog, QMessageBox,
    QHeaderView, QSizePolicy,
)
from PyQt6.QtGui import (
    QIcon, QImage, QPixmap, QPainter, QColor, QPalette,
    QDesktopServices, QShortcut, QKeySequence,
)
from PyQt6.QtCore import Qt, QTimer, pyqtSignal, QThread, QObject, QEvent, QRect, QPoint, QPointF, QByteArray, QUrl, QSize
from PyQt6 import sip

sys.path.insert(0, str(Path(__file__).resolve().parent))
from app.config import (
    HERE, WRITABLE_DIR as _CFG_WRITABLE_DIR, EFFECTS_DIR, GESTURES_FILE,
    BUILT_IN_GESTURES, TRIGGER_MODES,
    MODEL_HAND, MODEL_SEG, MODEL_FACE,
    GESTURE_HOLD_SECONDS, GESTURE_RELEASE_SECONDS,
    BG_COUNTDOWN_SECONDS, BG_CAPTURE_FRAMES,
)
from engine.loader import EffectLoader
from engine import air_draw
from engine.gestures import (
    load_bindings, save_bindings, _Gate,
    classify_gesture, hands_touch_at_chest, joined_palms, fingers_on_forehead,
)

if str(EFFECTS_DIR) not in sys.path:
    sys.path.insert(0, str(EFFECTS_DIR))
try:
    import text_overlay as text_overlay_fonts
except Exception:  # pragma: no cover - font dropdown falls back to "(Default)"
    text_overlay_fonts = None

# Writable on Windows packaged builds; same folder on normal runs.
WRITABLE_DIR = _CFG_WRITABLE_DIR
from ui.settings_store import (
    ALERT_SOUND,
    API_PORT,
    PRESETS_FILE,
    SETTINGS_FILE,
    SOUNDS_FILE,
    _chromakey,
    _play_sound_file,
    _prune_sound_procs,
    _stop_all_sounds,
)

from ui.themes import (
    BLUE_QSS, CHRISTMAS_DARK_QSS, CLASSIC_QSS_PATCH, DEFAULT_CUSTOM_COLORS,
    MONOCHROME_QSS, NOCTALIA_QSS, THEMES, _build_custom_qss, _contrast_text,
    _normalize_hex_color,
)
from pipeline.worker import CarpWorker


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------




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


def _find_vcam_device() -> str:
    """Platform default virtual-camera device (see ``platform_layer``)."""
    return platform_layer.find_vcam_device()


def _load_settings() -> dict:
    """Load settings from disk (delegates to settings_store)."""
    from ui.settings_store import load_settings
    return load_settings(_find_vcam_device())


# ---------------------------------------------------------------------------
# capture / MediaPipe worker (port of CarpApp._worker + _process_frame)
# ---------------------------------------------------------------------------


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
QToolTip {
    background: #262527; color: #D6D5D6; border: 1px solid #59585A;
    padding: 0 3px; font-size: 9px;
}
"""


# ---------------------------------------------------------------------------
# main window
# ---------------------------------------------------------------------------


from ui.tabs import TabsMixin, SegSwitch, _widget_alive
from ui.handlers import HandlersMixin


class CarpQt(TabsMixin, HandlersMixin, QMainWindow):
    log_signal = pyqtSignal(str)
    api_signal = pyqtSignal(str)

    TOGGLE_LABELS = {
        "glitch": "Glitch",
        "goku_teleport": "Goku",
        "face_pixelate": "Face Pixelate",
        "face_overlay": "Face Overlay",
        "full_overlay": "Full Overlay",
        "transform_png": "Add PNG",
        "add_png": "Add PNG",
        "text_overlay": "Text Overlay",
        "disappear": "Disappear",
        "ascii": "ASCII",
        "watchdog-Ayelinn(WIP)": "watchdog-Ayelinn(WIP)",
    }

    def __init__(self):
        super().__init__()
        self.setWindowTitle("CARP - Carp Camera Studio")
        self.resize(1280, 800)
        self.setMinimumSize(1100, 700)
        self.setAcceptDrops(True)

        self.settings = _load_settings()
        self.available_cameras = self._find_cameras()

        # --- gesture bindings (normalised; adds optional "sound" key) ---
        data = load_bindings()
        self.bindings_data = data
        self.bindings = data.get("bindings", {})
        self.gesture_list = list(data.get("gestures", BUILT_IN_GESTURES))
        for g in self.gesture_list:
            b = self.bindings.setdefault(g, {})
            b.setdefault("effect", "(None)")
            b.setdefault("mode", "hold")
            b.setdefault("sound", None)

        self.loader = EffectLoader()
        self.effect_names = self.loader.reload()

        # Apply saved Add PNG settings (multi-PNG).
        self.add_png_items = []  # list of dicts: {id,path}
        self._selected_add_png_id = None
        _tx_eff = self.loader.instances.get("add_png") or self.loader.instances.get("transform_png")
        if _tx_eff is not None:
            try:
                _tx_eff.fade_seconds = float(self.settings.get("add_png_fade_seconds",
                                                self.settings.get("transform_fade_seconds",
                                                self.settings.get("fade_seconds", 0.45))))
            except (TypeError, ValueError):
                pass
            saved_items = self.settings.get("add_pngs", [])
            if not isinstance(saved_items, list):
                saved_items = []
            # Migration from legacy single-PNG keys (no path was stored historically; nothing to recover)
            for it in saved_items:
                if not isinstance(it, dict):
                    continue
                path = it.get("path")
                if not path or not os.path.exists(path):
                    continue
                img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
                if img is None:
                    continue
                item_id = _tx_eff.add_png(path, img=img)
                if not item_id:
                    continue
                _tx_eff.set_size_scale(max(10, min(300, int(it.get("size_pct", 100)))) / 100.0, item_id=item_id)
                _tx_eff.set_anchor_mode(str(it.get("anchor_mode", "auto")), item_id=item_id)
                _tx_eff.set_manual_offset(int(it.get("offset_x", 0)), int(it.get("offset_y", 0)), item_id=item_id)
                self.add_png_items.append({"id": item_id, "path": path})
            if self.add_png_items:
                self._selected_add_png_id = self.add_png_items[-1]["id"]

        # Apply saved Text Overlay settings.
        self.text_overlay_color = (255, 255, 255)
        _txt_eff = self.loader.instances.get("text_overlay")
        if _txt_eff is not None:
            try:
                _txt_eff.set_text(str(self.settings.get("text_overlay_text", "")))
            except (TypeError, ValueError):
                pass
            try:
                _txt_eff.set_font_size(int(self.settings.get("text_overlay_size", 32)))
            except (TypeError, ValueError):
                pass
            try:
                _c = self.settings.get("text_overlay_color", [255, 255, 255])
                _txt_eff.set_color(int(_c[0]), int(_c[1]), int(_c[2]))
                self.text_overlay_color = (int(_c[0]), int(_c[1]), int(_c[2]))
            except (TypeError, ValueError, IndexError):
                self.text_overlay_color = (255, 255, 255)
            try:
                _txt_eff.set_font_family(str(self.settings.get("text_overlay_font", "")))
            except (TypeError, ValueError):
                pass
            try:
                _txt_eff.set_bold(bool(self.settings.get("text_overlay_bold", False)))
            except (TypeError, ValueError):
                pass
            try:
                _txt_eff.set_italic(bool(self.settings.get("text_overlay_italic", False)))
            except (TypeError, ValueError):
                pass
            try:
                _txt_eff.set_shadow(bool(self.settings.get("text_overlay_shadow", False)))
                _txt_eff.set_align(str(self.settings.get("text_overlay_align", "left")))
            except (TypeError, ValueError):
                pass
            try:
                _txt_eff.set_position(
                    int(self.settings.get("text_overlay_pos_x", 0)),
                    int(self.settings.get("text_overlay_pos_y", 0)))
            except (TypeError, ValueError):
                pass

        # --- sounds ---
        self.sounds = {}
        self.effect_sounds = {}
        self._load_sounds()

        # --- shared worker state (single dict referenced by the QThread) ---
        self.state = {
            "loader": self.loader,
            "bindings": self.bindings,
            "effect_sounds": self.effect_sounds,
            "gesture_list": self.gesture_list,
            "gesture_state": {
                g: {"pressed": False, "just_pressed": False,
                    "press_start": None, "release_start": None}
                for g in self.gesture_list
            },
            "gesture_gates": {g: _Gate() for g in ("two_hands_chest", "joined_palms", "fingers_forehead")},
            "effect_toggles": {g: False for g in self.gesture_list},
            "forced_effects": {},
            "background": None,
            "bg_state": "idle",
            "bg_phase_start": 0.0,
            "bg_frames": [],
            "bg_status": "Background: not captured",
            "gesture_status": "Hand: not detected",
            "transform_status": "",
            "last_detected_gesture": None,
            "last_detected_time": 0.0,
            "latest_preview": None,
            "latest_output": None,
            "trash_badges": [],
            "text_bbox": None,
            "text_handles": [],
            "png_handles": [],
            "selected_add_png_id": self._selected_add_png_id,
            "frame_counter": 0,
            "frame_lock": threading.Lock(),
            "models_ready": False,
            "stop_event": threading.Event(),
            "camera_index": self.available_cameras[0] if self.available_cameras else 0,
            "width": int(self.settings["width"]),
            "height": int(self.settings["height"]),
            "fps": int(self.settings["fps"]),
            "vcam_device": str(self.settings["vcam_device"]),
            "selector_mode": str(self.settings.get("selector_mode", "preview")),
            "chroma_similarity": float(self.settings.get("chroma_similarity", 0.35)),
            "gestures_enabled": bool(self.settings.get("gestures_enabled", True)),
            "air_draw_enabled": bool(self.settings.get("air_draw_enabled", False)),
            "air_draw_mode": str(self.settings.get("air_draw_mode", "draw")),
            "air_draw_color": tuple(self.settings.get("air_draw_color", (255, 255, 255))),
            "air_draw_thickness": int(self.settings.get("air_draw_thickness", 4)),
            "air_draw_strokes": [],  # [{color:(R,G,B), thickness:int, points:[(x,y),...]}]
            "air_draw_current": None, # same shape as a stroke, while pinching
            "air_draw_pinching": False,
            "air_draw_erasing": False,
            "air_draw_last": None,
            "air_draw_enabled": bool(self.settings.get("air_draw_enabled", False)),
            "air_draw_mode": str(self.settings.get("air_draw_mode", "draw")),
            "air_draw_color": tuple(self.settings.get("air_draw_color", (255, 255, 255))),
            "air_draw_thickness": int(self.settings.get("air_draw_thickness", 4)),
            "air_draw_strokes": [],  # [{color:(R,G,B), thickness:int, points:[(x,y),...]}]
            "air_draw_current": None, # same shape as a stroke, while pinching
            "air_draw_pinching": False,
            "air_draw_erasing": False,
            "air_draw_last": None,
            "chroma_key_rgb": tuple(self.settings.get("chroma_key_rgb", [0, 255, 0])),
        }
        self.forced_effects = self.state["forced_effects"]

        self.worker = None
        self.worker_thread = None
        self.http_server = None
        self._running = False
        self._last_shown_counter = -1
        self._toggle_buttons = {}
        self._gesture_status_items = {}
        self._sound_procs = []
        self.overlay_path = None
        self.transform_path = None  # legacy; no longer primary
        self.add_png_items = getattr(self, "add_png_items", [])
        self._selected_add_png_id = getattr(self, "_selected_add_png_id", None)
        self._preview_mirrored = bool(self.settings.get("preview_mirrored", False))
        self._last_status_msg = None
        # Drag-to-reposition state for an effect on the live preview.
        # Supports Add PNG (manual_offset) and Text Overlay (position).
        self._dragging_effect = None   # effect name being dragged, or None
        self._dragging_tx = False  # old name, kept so nothing yells
        self._drag_start_label_pos = None  # QPointF, where drag started (label coords)
        self._drag_offset_start = (0.0, 0.0)  # (x, y) offset at drag start
        self._drag_text_corner = None  # corner name when resizing text overlay
        self._drag_text_start_rect = None  # unclipped text rect at drag start
        self._drag_text_start_size = 32  # font size at drag start
        self._drag_png_start_placement = None  # (tx, ty, tw, th) at drag start
        self._drag_png_start_scale = 1.0
        self._drag_png_start_offset = (0.0, 0.0)
        self._drag_png_anchor_point = None
        self._last_frame_size = (0, 0)  # (w, h) of the frame last shown
        self._showing_placeholder = True
        self._placeholder_size = (0, 0)
        self._splash_pixmap = None
        self._splash_scaled = None
        self._frame_pixmap = None
        self._splash_opacity = 1.0
        self._splash_target = 1.0
        self._splash_anim_from = 1.0
        self._splash_anim_start = 0.0
        self._splash_duration = 2.0
        self._stop_pending = False
        self._stop_fade_done_time = 0.0

        self._build_ui()
        QTimer.singleShot(0, self._show_preview_placeholder)
        self._restore_window_geometry()
        self._setup_shortcuts()
        self.log_signal.connect(self._append_log_ui)
        self.api_signal.connect(self._append_api_ui)

        self._poll_timer = QTimer(self)
        self._poll_timer.timeout.connect(self._poll_ui)
        self._poll_timer.start(33)

        self._apply_theme(str(self.settings.get("theme", "Monochrome")))
        self._refresh_image_previews()
        self._sync_add_png_controls_from_selection()
        self._log("Ready. Pick a camera and press Start.")
        self._log("Shortcuts: Ctrl+S screenshot, Ctrl+F flip preview, Ctrl+R refresh cameras, Esc stop.")
        self._log("Effects loaded: " + (", ".join(self.effect_names) if self.effect_names else "(none)"))
        # quick startup checks (simple stuff so it's easier to debug)
        missing_models = [m for m in (MODEL_HAND, MODEL_SEG, MODEL_FACE) if not os.path.exists(os.path.join(HERE, m))]
        if missing_models:
            self._log("Missing model files: " + ", ".join(missing_models))
        else:
            self._log("Model files found (hand/segment/face).")
        if self.available_cameras:
            self._log("Cameras found: " + ", ".join(platform_layer.camera_label(c) for c in self.available_cameras))
        else:
            self._log("No camera found right now. You can still open the app and press Refresh later.")
        try:
            if platform_layer.IS_WINDOWS:
                self._log("Windows/Discord: install OBS Studio and start OBS Virtual Camera, then select 'OBS Virtual Camera' in Discord.")
        except Exception:
            pass
        self.start_http_api()


    def _clear_stale_widget_refs(self):
        """Drop widget refs before deleting a rebuilt central widget."""
        for attr, value in list(vars(self).items()):
            if isinstance(value, (QWidget, QTableWidgetItem, QListWidgetItem)):
                setattr(self, attr, None)
        self._bg_preview_id = None
        self._last_shown_counter = -1

    # ------------------------------------------------------------------ utils

    def _find_cameras(self):
        cams = platform_layer.find_cameras()
        saved = self.settings.get("camera_index")
        try:
            saved = int(saved) if saved is not None else None
        except Exception:
            saved = None
        if saved is not None and saved in cams:
            cams = [saved] + [c for c in cams if c != saved]
        return cams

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

    def _update_status_bar(self):
        return  # bottom status line removed from the UI
        cam = getattr(self, "cam_combo", None)
        cam_text = cam.currentText() if _widget_alive(cam) else "(no camera)"
        if self._running:
            w, h = self._last_frame_size
            if w <= 0 or h <= 0:
                w = int(self.settings.get("width", 640))
                h = int(self.settings.get("height", 480))
        else:
            w = int(self.settings.get("width", 640))
            h = int(self.settings.get("height", 480))
        fps = self.settings.get("fps", 30)
        mirror = " | mirrored" if self._preview_mirrored else ""
        msg = (f"{'LIVE' if self._running else 'IDLE'} | {cam_text} | "
               f"{w}x{h} @ {fps} fps{mirror} | "
               "Ctrl+S shot · Ctrl+F flip · Esc stop")
        if msg != self._last_status_msg:
            self.statusBar().showMessage(msg)
            self._last_status_msg = msg

    def _save_settings(self):
        """Persist current user settings to disk."""
        try:
            from ui.settings_store import save_settings
            save_settings(self.settings)
        except Exception as e:
            try:
                self._log(f"Failed to save settings: {e}")
            except Exception:
                pass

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

    def _save_window_geometry(self):
        try:
            self.settings["window_geometry"] = bytes(self.saveGeometry()).hex()
        except Exception:
            self.settings["window_geometry"] = None
        self._save_settings()

    def _setup_shortcuts(self):
        shortcuts = (
            ("Ctrl+S", self._save_screenshot),
            ("Ctrl+F", self._toggle_preview_flip_shortcut),
            ("Ctrl+R", self._refresh_cameras),
            ("Esc", self._panic_stop),
        )
        for key, slot in shortcuts:
            sc = QShortcut(QKeySequence(key), self)
            sc.activated.connect(slot)


    def _custom_theme_colors(self):
        raw = self.settings.get("custom_theme")
        if not isinstance(raw, dict):
            raw = {}
        return {k: _normalize_hex_color(raw.get(k), v) for k, v in DEFAULT_CUSTOM_COLORS.items()}

    def _theme_qss_for(self, name: str) -> str:
        if name == "Custom":
            return _build_custom_qss(self._custom_theme_colors())
        return THEMES.get(name, MONOCHROME_QSS) or MONOCHROME_QSS

    # Exact button label -> icon file in icons/phosphor/
    BUTTON_ICONS = {
        "Start": "play", "Stop": "stop", "Screenshot": "screenshot",
        "Shots": "folder", "Flip: OFF": "flip", "Flip: ON": "flip",
        "Refresh": "refresh",
        "Add PNG": "add_image", "Pick Overlay": "add_image",
        "Pick Overlay Image": "add_image", "Pick Image": "add_image",
        "Delete": "trash", "\U0001F5D1": "trash",
        "Reset": "reset", "Reset position": "reset",
        "Reset to Defaults": "reset", "Reset custom colors": "reset",
        "Draw": "pencil", "Erase": "eraser", "Auto": "auto",
        "Clear": "clear", "Clear Drawing": "clear", "Clear Log": "clear",
        "Save Preset": "save", "Save Bindings": "save",
        "Import": "import", "Import Script": "import",
        "Import Script (.py)": "import", "Export": "export",
        "Add Sound...": "add_sound", "Stop All Sounds": "mute",
        "Stop All Sounds (shhh)": "mute",
    }

    def _button_icon_colors(self):
        """(normal, checked) icon colors for the active theme."""
        name = str(self.settings.get("theme", "Graphite"))
        if name == "Custom":
            c = self._custom_theme_colors()
            return c["text"], _contrast_text(c["accent"])
        return {
            "Graphite": ("#D6D5D6", "#0A090A"),
            "Noctalia": ("#c9d1d9", "#ffffff"),
            "Christmas Dark": ("#f2e9e4", "#f7fff9"),
            "Blue": ("#e6f0ff", "#07111f"),
        }.get(name, ("#e0e0e0", "#111114"))

    def _set_button_icon(self, btn, icon_name=None):
        if icon_name is None:
            icon_name = btn.property("icon_name") or self.BUTTON_ICONS.get(btn.text())
        if btn is getattr(self, "chroma_color_btn", None):
            icon_name = "palette"
        if not icon_name:
            return
        raw = QPixmap(str(Path(HERE) / "icons" / "phosphor" / f"{icon_name}.png"))
        if raw.isNull():
            return  # no file: keep the text-only button
        normal, checked = self._button_icon_colors()
        if btn is getattr(self, "chroma_color_btn", None):
            normal = checked = "#000000"  # sits on the key color
        icon = QIcon()
        for color, mode, state in (
            (normal, QIcon.Mode.Normal, QIcon.State.Off),
            (checked, QIcon.Mode.Normal, QIcon.State.On),
            ("#838283", QIcon.Mode.Disabled, QIcon.State.Off),
            (checked, QIcon.Mode.Disabled, QIcon.State.On),
        ):
            icon.addPixmap(_tint_pixmap(raw, color, size=64), mode, state)
        btn.setProperty("icon_name", icon_name)
        btn.setIcon(icon)
        btn.setIconSize(QSize(16, 16))
        if btn is not getattr(self, "chroma_color_btn", None) and btn.text():
            label = btn.text().replace("\U0001F5D1", "").rstrip(".")
            if label and not btn.toolTip():
                btn.setToolTip(label)
            btn.setText("")
            btn.installEventFilter(self)

    def _apply_button_icons(self):
        for btn in self.findChildren(QPushButton):
            self._set_button_icon(btn)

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

    # ------------------------------------------------------------------ sounds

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

    def _warn_popup(self, title, text):
        self._play_alert()
        QMessageBox.warning(self, title, text)

    def _info_popup(self, title, text):
        self._play_alert()
        QMessageBox.information(self, title, text)

    def _ask_popup(self, title, text):
        self._play_alert()
        answer = QMessageBox.question(
            self, title, text,
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No)
        return answer == QMessageBox.StandardButton.Yes

    def _on_effect_sound(self, effect_name: str):
        sound_name = self.effect_sounds.get(effect_name)
        if sound_name:
            self._play_sound_by_name(sound_name)

    # ------------------------------------------------------------------ UI build

    def _on_tab_changed(self, idx):
        pass




def main():
    app = QApplication(sys.argv)
    app.setStyleSheet(MONOCHROME_QSS)
    win = CarpQt()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
