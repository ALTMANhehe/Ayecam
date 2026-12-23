#!/usr/bin/env python3
"""Ayecam — Webcam Effects Studio (PyQt6)

Full Qt port of the Tkinter studio in ``app.py``: same MediaPipe worker,
gesture bindings, effects, background capture and virtual-camera output,
plus soundboard / sound-trigger assignments, a small HTTP API and settings.

The worker runs on a ``QThread`` and talks to the UI only through signals
and a lock-guarded "latest preview frame" holder (mirrors the Tkinter
polling design).  Greenscreen keying, when selected in Settings, is applied
to the preview frame only — the virtual camera always receives the clean
composite.
"""

import os

# Silence OpenCV's chatty probe warnings before cv2 is imported anywhere
# (we also never blindly open non-capture devices, see ``platform_layer``).
os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")

# Some desktops set QT_STYLE_OVERRIDE to a style this app doesn't ship.
# We apply our own QSS anyway, so ignore the broken override quietly.
os.environ.pop("QT_STYLE_OVERRIDE", None)

# MediaPipe 1.x can SIGKILL itself when desktop startup gives the process
# RLIMIT_RTTIME=0 (common with pipewire/portal on this machine). Its internal
# profiler has an off switch; use it before mediapipe is imported.
os.environ["CPUPROFILE_FREQUENCY"] = "0"

import sys
import time
import threading
import json
import copy
from pathlib import Path
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
import urllib.parse

import platform_layer

if os.environ.get("WAYLAND_DISPLAY") and "QT_QPA_PLATFORM" not in os.environ:
    os.environ["QT_QPA_PLATFORM"] = "wayland"

import cv2
import numpy as np

try:  # belt-and-braces on top of the env var (OpenCV >= 4.8 API)
    cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)
except Exception:
    pass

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
    QListWidget, QListWidgetItem, QScrollArea, QCheckBox, QTabBar, QStyle, QStyleOptionTab,
    QDoubleSpinBox, QSpinBox, QSlider, QColorDialog, QMessageBox,
    QHeaderView, QSizePolicy,
)
from PyQt6.QtGui import (
    QIcon, QImage, QPixmap, QPainter, QColor, QPalette,
    QDesktopServices, QShortcut, QKeySequence,
)
from PyQt6.QtCore import Qt, QTimer, pyqtSignal, QThread, QObject, QEvent, QRect, QByteArray, QUrl
from PyQt6 import sip

sys.path.insert(0, str(Path(__file__).resolve().parent))
import app as backend
from app import (
    HERE, EFFECTS_DIR, GESTURES_FILE, BUILT_IN_GESTURES, TRIGGER_MODES,
    MODEL_HAND, MODEL_SEG, MODEL_FACE,
    GESTURE_HOLD_SECONDS, GESTURE_RELEASE_SECONDS,
    BG_COUNTDOWN_SECONDS, BG_CAPTURE_FRAMES,
    load_bindings, save_bindings, EffectLoader, _Gate,
    classify_gesture, hands_touch_at_chest, joined_palms, fingers_on_forehead,
)

SOUNDS_FILE = os.path.join(HERE, "sounds.json")
SETTINGS_FILE = os.path.join(HERE, "settings.json")
PRESETS_FILE = os.path.join(HERE, "presets.json")
API_PORT = 8765
ALERT_SOUND = os.path.join(HERE, "sounds", "alert-6-by-vj.mp3")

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

CLASSIC_QSS_PATCH = """
/* OG button/tab sizing for Classic UI mode */
QPushButton { padding: 8px 16px; }
QTabBar::tab { min-width: 54px; min-height: 30px; padding: 4px 14px; margin-right: 6px; border-radius: 15px; font-size: 10px; }
"""

THEMES = {
    "Monochrome": MONOCHROME_QSS,
    "Noctalia": NOCTALIA_QSS,
    "Christmas Dark": CHRISTMAS_DARK_QSS,
    "Blue": BLUE_QSS,
}

# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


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


def _find_vcam_device() -> str:
    """Platform default virtual-camera device (see ``platform_layer``)."""
    return platform_layer.find_vcam_device()


def _load_settings() -> dict:
    defaults = {
        "theme": "Monochrome",
        "ui_mode": "New",                    # "New" | "Classic"
        "width": 640,
        "height": 480,
        "fps": 30,
        "camera_index": 0,
        "vcam_device": _find_vcam_device(),
        "selector_mode": "preview",          # "preview" | "greenscreen"
        "chroma_similarity": 0.35,           # 0..1
        "chroma_key_rgb": [0, 255, 0],
        "fade_seconds": 1.0,
        "transform_fade_seconds": 0.45,      # Transform PNG's own fade (s)
        "transform_size_percent": 100,       # Transform PNG size multiplier %
        "transform_anchor_mode": "auto",     # "auto" | "bottom" | "middle"
        "window_geometry": None,             # saved main-window size/position
        "preview_mirrored": False,           # preview-only mirror toggle
    }
    try:
        if os.path.exists(SETTINGS_FILE):
            with open(SETTINGS_FILE, "r", encoding="utf-8") as f:
                defaults.update(json.load(f))
    except Exception:
        pass
    return defaults


_sound_procs = []
_sound_lock = threading.Lock()


def _prune_sound_procs():
    with _sound_lock:
        _sound_procs[:] = [p for p in _sound_procs if p.poll() is None]


def _play_sound_file(path: str) -> bool:
    """Play *path* in a fresh player process.

    Every call spawns a new process — deliberately no reuse/debounce — so
    rapid clicks on a soundboard button re-trigger playback immediately
    even while a previous instance is still playing.
    """
    def _register(proc):
        with _sound_lock:
            _sound_procs.append(proc)
        _prune_sound_procs()

    return platform_layer.play_sound_file(path, _register)


def _stop_all_sounds():
    with _sound_lock:
        procs = list(_sound_procs)
        _sound_procs.clear()
    for proc in procs:
        try:
            proc.terminate()
        except Exception:
            pass


def _chromakey(frame_bgr: np.ndarray, key_rgb, similarity: float) -> np.ndarray:
    """Replace pixels close to *key_rgb* with a checkerboard (preview only)."""
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB).astype(np.float32)
    key = np.array(key_rgb, dtype=np.float32)
    dist = np.linalg.norm(rgb - key, axis=2) / (255.0 * np.sqrt(3.0))
    mask = dist <= float(similarity)
    if not mask.any():
        return frame_bgr
    h, w = mask.shape
    cell = 16
    yy, xx = np.mgrid[0:h, 0:w]
    checker = np.where(((xx // cell) + (yy // cell)) % 2 == 0, 192, 96).astype(np.uint8)
    rgb[mask] = checker[mask][:, None]
    return cv2.cvtColor(rgb.astype(np.uint8), cv2.COLOR_RGB2BGR)


class CenteredTabBar(QTabBar):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.icon_cache = {}  # index -> (light_pixmap, dark_pixmap)
        self.setUsesScrollButtons(False)
        self.setExpanding(False)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)

        font = painter.font()
        font.setPointSize(8)
        painter.setFont(font)

        # Draw each tab pill explicitly via CE_TabBarTabShape instead of
        # QTabBar.paintEvent (which emits the stray top/base line above the
        # tab strip). Tabs show an icon with a short label below it.
        for i in range(self.count()):
            opt = QStyleOptionTab()
            self.initStyleOption(opt, i)
            self.style().drawControl(QStyle.ControlElement.CE_TabBarTabShape,
                                     opt, painter, self)

            pair = self.icon_cache.get(i)
            if pair:
                light_px, dark_px = pair
                pix = dark_px if i == self.currentIndex() else light_px
                if pix and not pix.isNull():
                    rect = self.tabRect(i)
                    # icon in the upper portion
                    icon_h = int(rect.height() * 0.55)
                    x = rect.x() + (rect.width() - pix.width()) // 2
                    y = rect.y() + (icon_h - pix.height()) // 2
                    painter.drawPixmap(x, y, pix)

                    # label text below the icon
                    text = opt.text
                    if text:
                        text_rect = QRect(rect.x(), rect.y() + icon_h,
                                          rect.width(), rect.height() - icon_h)
                        painter.setPen(
                            opt.palette.color(QPalette.ColorRole.WindowText))
                        painter.drawText(text_rect,
                                         Qt.AlignmentFlag.AlignHCenter |
                                         Qt.AlignmentFlag.AlignVCenter, text)


# ---------------------------------------------------------------------------
# capture / MediaPipe worker (port of AyecamApp._worker + _process_frame)
# ---------------------------------------------------------------------------


class AyecamWorker(QObject):
    log_signal = pyqtSignal(str)
    effect_sound_triggered = pyqtSignal(str)   # effect name whose assigned sound should play
    finished_signal = pyqtSignal()

    def __init__(self, state: dict):
        super().__init__()
        self.state = state
        self.hand_landmarker = None
        self.segmenter = None
        self.face_detector = None
        self.last_frame_time = time.monotonic()
        self._seg_debug_done = False
        self._gesture_first_log = None
        self._was_active = set()

    def _log(self, message: str):
        print(message, flush=True)
        self.log_signal.emit(message)

    def run(self):
        st = self.state
        stop_event = st["stop_event"]
        cap = platform_layer.open_camera(st["camera_index"])
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, st["width"])
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, st["height"])
        cap.set(cv2.CAP_PROP_FPS, st["fps"])
        cam = None
        try:
            if not cap.isOpened():
                self._log(f"ERROR: could not open camera {platform_layer.camera_label(st['camera_index'])}")
                return

            def make_base_options(model):
                return BaseOptions(model_asset_path=os.path.join(HERE, model))

            missing = []
            for model_name in (MODEL_HAND, MODEL_SEG, MODEL_FACE):
                model_path = os.path.join(HERE, model_name)
                if not os.path.exists(model_path):
                    missing.append(model_name)
            if missing:
                self._log("WARNING: missing model file(s): " + ", ".join(missing))
                self._log("Put the missing model files in the project folder, then restart.")

            try:
                hand_opts = HandLandmarkerOptions(
                    base_options=make_base_options(MODEL_HAND),
                    running_mode=vision.RunningMode.VIDEO,
                    num_hands=2,
                    min_hand_detection_confidence=0.6,
                    min_hand_presence_confidence=0.6,
                    min_tracking_confidence=0.6,
                )
                seg_opts = ImageSegmenterOptions(
                    base_options=make_base_options(MODEL_SEG),
                    running_mode=vision.RunningMode.VIDEO,
                    output_category_mask=True,
                    output_confidence_masks=True,
                )
                self.hand_landmarker = HandLandmarker.create_from_options(hand_opts)
                self.segmenter = ImageSegmenter.create_from_options(seg_opts)
                face_opts = FaceDetectorOptions(
                    base_options=make_base_options(MODEL_FACE),
                )
                self.face_detector = FaceDetector.create_from_options(face_opts)
                st["models_ready"] = True
                self._log("MediaPipe models loaded (VIDEO mode). Hand + segmentation + face ready.")
            except Exception as exc:
                self._log(f"ERROR initializing MediaPipe: {exc}")
                st["models_ready"] = False
                self._log("Tip: check that the .task/.tflite model files exist and are not corrupted.")

            # Try to open the virtual camera at the configured resolution.
            # If that fails (e.g., the physical camera provides a different size),
            # we will retry later with the actual frame dimensions.
            has_vcam = False
            cam = None
            try:
                cam = pyvirtualcam.Camera(
                    width=st["width"], height=st["height"], fps=st["fps"],
                    device=st["vcam_device"],
                    fmt=pyvirtualcam.PixelFormat.RGB,
                )
                self._log(f"Virtual camera on {st['vcam_device']} "
                          f"({st['width']}x{st['height']}@{st['fps']:.0f}fps)")
                has_vcam = True
            except Exception as exc:
                self._log(f"WARNING: virtual camera unavailable ({exc}) — running preview only")
                has_vcam = False

            self.last_frame_time = time.monotonic()
            while not stop_event.is_set():
                t0 = time.monotonic()
                ret, frame = cap.read()
                if not ret:
                    time.sleep(0.01)
                    continue
                frame = cv2.flip(frame, 1)  # selfie view
                st["vcam"] = cam if has_vcam else None
                self._process_frame(frame, t0)
        except Exception as exc:  # pragma: no cover - device errors etc.
            self._log(f"ERROR: {exc}")
        finally:
            cap.release()
            if cam is not None:
                try:
                    cam.close()
                except Exception:
                    pass
            st["models_ready"] = False
            self._log("Stopped.")
            self.finished_signal.emit()

    def _process_frame(self, frame, t0):
        st = self.state
        cam = st.get("vcam")
        person_mask = None
        detected_gesture = None
        dt = t0 - self.last_frame_time
        self.last_frame_time = t0
        if dt <= 0 or dt > 0.5:
            dt = 1.0 / st["fps"]

        # Track actual FPS (exponential moving average)
        inst_fps = 1.0 / dt if dt > 0 else st["fps"]
        if "actual_fps" not in st:
            st["actual_fps"] = inst_fps
        else:
            st["actual_fps"] = st["actual_fps"] * 0.9 + inst_fps * 0.1

        timestamp_ms = int(time.monotonic() * 1000)
        now = time.monotonic()
        gesture_list = st["gesture_list"]
        bindings = st["bindings"]
        gesture_state = st["gesture_state"]

        if st["models_ready"]:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

            hand_result = self.hand_landmarker.detect_for_video(mp_image, timestamp_ms)
            hands = hand_result.hand_landmarks or []

            seg_result = self.segmenter.segment_for_video(mp_image, timestamp_ms)
            person_mask = self._person_mask(seg_result, frame.shape[:2])
            if person_mask is None or float(person_mask.mean()) == 0.0:
                person_mask = np.zeros(frame.shape[:2], dtype=np.uint8)
                if not self._seg_debug_done:
                    self._seg_debug_done = True
                    try:
                        cm = np.asarray(seg_result.category_mask.numpy_view())
                        self._log(f"DEBUG seg: category_mask shape={cm.shape} "
                                  f"min={cm.min():.3f} max={cm.max():.3f} mean={cm.mean():.3f}")
                    except Exception as e:
                        self._log(f"DEBUG seg: category_mask error: {e}")

            faces = []
            if self.face_detector is not None:
                try:
                    face_result = self.face_detector.detect_for_video(mp_image, timestamp_ms)
                    for detection in face_result.detections:
                        bb = detection.bounding_box
                        faces.append((bb.origin_x, bb.origin_y, bb.width, bb.height))
                except Exception:
                    faces = []

            if len(hands) >= 2:
                if hands_touch_at_chest(hands, st["width"], st["height"], person_mask):
                    detected_gesture = "two_hands_chest"
                elif joined_palms(hands, st["width"], st["height"]):
                    detected_gesture = "joined_palms"
            if detected_gesture is None and len(hands) >= 1:
                single = classify_gesture(hands[0])
                if single in ("two_finger_seal", "open_palm", "closed_fist", "pointing_index"):
                    detected_gesture = single
            if detected_gesture is None and len(hands) >= 1 and faces:
                if fingers_on_forehead(hands, faces, st["width"], st["height"]):
                    detected_gesture = "fingers_forehead"

            if detected_gesture:
                st["last_detected_gesture"] = detected_gesture
                st["last_detected_time"] = now
                if self._gesture_first_log != detected_gesture:
                    self._gesture_first_log = detected_gesture
                    mnz = int(np.count_nonzero(person_mask)) if person_mask is not None else -1
                    self._log(f"Gesture detected: {detected_gesture} (mask pixels: {mnz})")
            else:
                if now - st["last_detected_time"] > 1.0:
                    st["last_detected_gesture"] = None

        st["gesture_status"] = (f"Hand: {st['last_detected_gesture']}"
                                 if st["last_detected_gesture"] else "Hand: not detected")

        # Live Transform PNG anchor indicator: run this cheap probe every
        # frame even when the effect is not active, so the UI can show
        # standing vs sitting before you toggle the effect.
        try:
            _tx_probe = st["loader"].instances.get("transform_png")
            if _tx_probe is not None and hasattr(_tx_probe, "_probe_anchor"):
                _tx_probe._probe_anchor(person_mask, frame.shape)
                st["transform_status"] = getattr(_tx_probe, "anchor_status", "") or ""
        except Exception:
            pass

        # --- gesture debounce / toggle logic (identical to app.py) ---
        for gesture in gesture_list:
            s = gesture_state[gesture]
            detected = (detected_gesture == gesture)
            s["just_pressed"] = False
            if gesture in st["gesture_gates"]:
                gate = st["gesture_gates"][gesture]
                just_pressed = gate.update(detected, now)
                s["just_pressed"] = just_pressed
                if just_pressed:
                    s["pressed"] = True
                    s["press_start"] = now
                elif detected:
                    s["pressed"] = True
                    s["release_start"] = None
                else:
                    if s["release_start"] is None:
                        s["release_start"] = now
                    if (now - s["release_start"]) >= GESTURE_RELEASE_SECONDS:
                        s["pressed"] = False
                        s["release_start"] = None
            else:
                if detected:
                    if s["press_start"] is None:
                        s["press_start"] = now
                    if not s["pressed"] and s["press_start"] is not None \
                            and (now - s["press_start"]) >= GESTURE_HOLD_SECONDS:
                        s["pressed"] = True
                        s["just_pressed"] = True
                    s["release_start"] = None
                else:
                    if s["pressed"]:
                        if s["release_start"] is None:
                            s["release_start"] = now
                        if (now - s["release_start"]) >= GESTURE_RELEASE_SECONDS:
                            s["pressed"] = False
                            s["press_start"] = None
                            s["release_start"] = None
                    else:
                        s["press_start"] = None
                        s["release_start"] = None



        # --- apply effects ---
        out = frame.copy()
        applied_effects = set()
        candidate_effects = set()
        for gesture in gesture_list:
            effect_name = bindings.get(gesture, {}).get("effect", "(None)")
            if effect_name != "(None)":
                candidate_effects.add(effect_name)
        for k in st["forced_effects"]:
            candidate_effects.add(k)

        # Face pixelate runs first on the clean frame; overlays draw
        # afterwards, so faces inside overlay art aren't detected/censored.
        # face_pixelate needs ``raw_frame`` to find real user faces.
        def _effect_priority(name):
            if name == "face_pixelate":
                return 0
            if name in ("face_overlay", "full_overlay", "transform_png"):
                return 2
            return 1

        loader = st["loader"]
        for effect_name in sorted(candidate_effects, key=_effect_priority):
            if effect_name == "(None)" or effect_name not in loader.instances:
                continue
            if effect_name in applied_effects:
                continue
            applied_effects.add(effect_name)

            active = bool(st["forced_effects"].get(effect_name, False))
            for gesture in gesture_list:
                binding = bindings.get(gesture, {})
                if binding.get("effect", "(None)") == effect_name:
                    mode = binding.get("mode", "hold")
                    s = gesture_state[gesture]
                    if mode == "hold":
                        active = active or s["pressed"]
                    else:
                        active = active or st["effect_toggles"].get(gesture, False)
                        if s["just_pressed"]:
                            st["effect_toggles"][gesture] = not st["effect_toggles"].get(gesture, False)
                            active = active or st["effect_toggles"][gesture]
                    break

            effect = loader.instances[effect_name]
            try:
                effect_apply = effect.apply
                try:
                    out = effect_apply(out, st["background"], person_mask, active, dt, raw_frame=frame)
                except TypeError:
                    out = effect_apply(out, st["background"], person_mask, active, dt)
                # Log only on the rising edge (the Tkinter build logged
                # every frame while active, flooding the status view).
                if active and effect_name not in self._was_active:
                    self._log(f"Effect '{effect_name}' ACTIVE "
                              f"(mask={'ok' if person_mask is not None else 'NONE'}, "
                              f"bg={'ok' if st['background'] is not None else 'NONE'})")
                    # Rising edge for this effect → fire its assigned sound
                    effect_sounds = st.get("effect_sounds", {})
                    sound_name = effect_sounds.get(effect_name)
                    if sound_name:
                        self.effect_sound_triggered.emit(effect_name)
                if active:
                    self._was_active.add(effect_name)
                else:
                    self._was_active.discard(effect_name)
            except Exception as exc:  # pragma: no cover - keep studio running
                self._log(f"Effect '{effect_name}' error: {exc}")

        # --- background capture state machine ---
        preview_frame = out.copy()
        if st["bg_state"] == "countdown":
            remaining = BG_COUNTDOWN_SECONDS - (now - st["bg_phase_start"])
            if remaining > 0:
                self._draw_overlay(preview_frame, f"Step out of frame: {int(np.ceil(remaining))}")
            else:
                st["bg_state"] = "capturing"
                st["bg_frames"] = []
                st["bg_phase_start"] = now
                self._draw_overlay(preview_frame, "Capturing background...")
        elif st["bg_state"] == "capturing":
            st["bg_frames"].append(frame.copy())
            self._draw_overlay(preview_frame,
                               f"Capturing background... {len(st['bg_frames'])}/{BG_CAPTURE_FRAMES}")
            if len(st["bg_frames"]) >= BG_CAPTURE_FRAMES:
                stack = np.stack(st["bg_frames"], axis=0)
                st["background"] = np.median(stack, axis=0).astype(np.uint8)
                st["bg_state"] = "idle"
                st["bg_frames"] = []
                st["bg_status"] = "Background: captured"
                self._log("Background captured (median frame).")

        # On-screen gesture feedback (preview only, not the cam output)
        # Always show FPS; show gesture line only when a gesture is detected
        fps_val = st.get("actual_fps", st["fps"])
        lines = [f"FPS: {fps_val:.1f}"]
        if st["last_detected_gesture"]:
            active_bindings = [
                g for g in gesture_list
                if bindings.get(g, {}).get("effect", "(None)") != "(None)"
                and bindings.get(g, {}).get("effect", "(None)") in loader.instances
            ]
            tag = st["last_detected_gesture"]
            if st["last_detected_gesture"] in active_bindings:
                tag += " → EFFECT ACTIVE" if gesture_state.get(
                    st["last_detected_gesture"], {}).get("pressed", False) else " → bound"
            lines.append(f"Gesture: {tag}")
        self._draw_top_left_overlay(preview_frame, lines)

        # --- virtual cam output (RGB) — clean, no UI overlays, no keying ---
        if cam is not None:
            try:
                # Resize output to match virtual camera resolution if needed
                vcam_w, vcam_h = cam.width, cam.height
                if out.shape[1] != vcam_w or out.shape[0] != vcam_h:
                    out_vcam = cv2.resize(out, (vcam_w, vcam_h), interpolation=cv2.INTER_LINEAR)
                else:
                    out_vcam = out
                cam.send(cv2.cvtColor(out_vcam, cv2.COLOR_BGR2RGB))
            except Exception as exc:
                self._log(f"Virtual camera send error ({exc}) — disabling vcam")
                try:
                    cam.close()
                except Exception:
                    pass
                cam = None
                st["vcam"] = None

        # --- greenscreen selector preview (UI only) ---
        if st.get("selector_mode") == "greenscreen":
            preview_frame = _chromakey(
                preview_frame, st.get("chroma_key_rgb", (0, 255, 0)),
                st.get("chroma_similarity", 0.35))

        with st["frame_lock"]:
            st["latest_preview"] = preview_frame
            st["frame_counter"] += 1

    @staticmethod
    def _person_mask(seg_result, frame_shape=None):
        """Convert ImageSegmenter output to a uint8 person mask (255 = person)."""
        empty = np.zeros(frame_shape or (480, 640), dtype=np.uint8)
        if seg_result is None:
            return empty
        arr = None
        try:
            mask_img = seg_result.category_mask
            if mask_img is not None:
                arr = np.asarray(mask_img.numpy_view())
        except Exception:
            arr = None
        if arr is None:
            try:
                conf_masks = seg_result.confidence_masks
                if conf_masks and len(conf_masks) > 0 and conf_masks[0] is not None:
                    arr = np.asarray(conf_masks[0].numpy_view())
            except Exception:
                arr = None
        if arr is None:
            return empty
        arr = np.squeeze(arr)
        if arr.ndim == 3:
            arr = arr[..., 0]
        if arr.ndim != 2:
            return empty
        h, w = arr.shape
        if h == 0 or w == 0:
            return empty
        corners = [arr[0, 0], arr[0, w - 1], arr[h - 1, 0], arr[h - 1, w - 1]]
        center = arr[h // 2, w // 2]
        if np.mean(corners) > 0.5 and center < 0.5:
            arr = 1.0 - arr
        person_mask = (arr > 0.5).astype(np.uint8) * 255
        person_mask = cv2.GaussianBlur(person_mask, (0, 0), 8)
        return person_mask

    @staticmethod
    def _draw_overlay(frame, text):
        """Draw a centered status overlay on a BGR frame (in place)."""
        h, w = frame.shape[:2]
        font = cv2.FONT_HERSHEY_SIMPLEX
        (tw, th), _ = cv2.getTextSize(text, font, 1.0, 2)
        x = (w - tw) // 2
        y = (h + th) // 2
        cv2.rectangle(frame, (x - 10, y - th - 10), (x + tw + 10, y + 10), (0, 0, 0), -1)
        cv2.putText(frame, text, (x, y), font, 1.0, (0, 255, 255), 2, cv2.LINE_AA)

    @staticmethod
    def _draw_top_left_overlay(frame, lines, font_scale=0.5, color=(255, 255, 255), thickness=1, margin=10, line_spacing=4):
        """Draw multiple lines of text at top-left of frame (no background)."""
        if not lines:
            return
        h, w = frame.shape[:2]
        font = cv2.FONT_HERSHEY_SIMPLEX
        y = margin
        for text in lines:
            (tw, th), _ = cv2.getTextSize(text, font, font_scale, thickness)
            x = margin
            cv2.putText(frame, text, (x, y + th), font, font_scale, color, thickness, cv2.LINE_AA)
            y += th + line_spacing


# ---------------------------------------------------------------------------
# main window
# ---------------------------------------------------------------------------


class AyecamQt(QMainWindow):
    log_signal = pyqtSignal(str)
    api_signal = pyqtSignal(str)

    TOGGLE_LABELS = {
        "glitch": "Glitch",
        "goku_teleport": "Goku",
        "face_pixelate": "Face Pixelate",
        "face_overlay": "Face Overlay",
        "full_overlay": "Full Overlay",
        "transform_png": "Transform PNG",
    }

    def __init__(self):
        super().__init__()
        self.setWindowTitle("Ayecam - Webcam Effects Studio (dont ask why its called ayecam)")
        self.resize(1020, 720)
        self.setMinimumSize(760, 620)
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

        # Apply saved Transform PNG size, anchor mode and fade.
        _tx_eff = self.loader.instances.get("transform_png")
        if _tx_eff is not None:
            if hasattr(_tx_eff, "size_scale"):
                try:
                    _tx_eff.size_scale = max(50, min(300, int(self.settings.get("transform_size_percent", 100)))) / 100.0
                except (TypeError, ValueError):
                    pass
            if hasattr(_tx_eff, "anchor_mode"):
                _amode = str(self.settings.get("transform_anchor_mode", "auto"))
                _tx_eff.anchor_mode = _amode if _amode in ("auto", "bottom", "middle") else "auto"
            if hasattr(_tx_eff, "fade_seconds"):
                try:
                    # Transform PNG has its own fade control (falls back to
                    # the shared overlay fade for older settings files).
                    _tx_fade = self.settings.get("transform_fade_seconds",
                                                 self.settings.get("fade_seconds", 0.45))
                    _tx_eff.fade_seconds = float(_tx_fade)
                except (TypeError, ValueError):
                    pass
            # Apply saved manual drag position (X/Y offset in frame pixels).
            if hasattr(_tx_eff, "set_manual_offset"):
                try:
                    _off_x = int(self.settings.get("transform_offset_x", 0))
                    _off_y = int(self.settings.get("transform_offset_y", 0))
                    _tx_eff.set_manual_offset(_off_x, _off_y)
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
        self.transform_path = None
        self._preview_mirrored = bool(self.settings.get("preview_mirrored", False))
        self._last_status_msg = None
        # Drag-to-reposition state for the Transform PNG on the live preview.
        self._dragging_tx = False
        self._drag_start_label_pos = None  # QPoint, where drag started (label coords)
        self._drag_offset_start = (0.0, 0.0)  # (x, y) offset at drag start
        self._last_frame_size = (0, 0)  # (w, h) of the frame last shown

        self._build_ui()
        self._build_status_mode_switch()
        self._restore_window_geometry()
        self._setup_shortcuts()
        self.log_signal.connect(self._append_log_ui)
        self.api_signal.connect(self._append_api_ui)

        self._poll_timer = QTimer(self)
        self._poll_timer.timeout.connect(self._poll_ui)
        self._poll_timer.start(33)

        self._apply_theme(str(self.settings.get("theme", "Monochrome")))
        self._refresh_image_previews()
        self._log("Ready. Pick a camera and press Start.")
        self._log("Shortcuts: Ctrl+S screenshot, Ctrl+F flip preview, Ctrl+R refresh cameras, Ctrl+M UI mode, Esc stop.")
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
        self.start_http_api()
        self._apply_ui_mode()

    def _build_status_mode_switch(self):
        """Permanent UI switch so Classic is not a one-way trip."""
        bar = self.statusBar()
        bar.addPermanentWidget(QLabel("UI:"))
        combo = QComboBox()
        combo.addItems(["New", "Classic"])
        combo.setCurrentText(str(self.settings.get("ui_mode", "New")))
        combo.setFixedWidth(88)
        combo.setToolTip("Switch UI mode. Yes, Classic has a way back now.")
        combo.currentTextChanged.connect(self._on_ui_mode_changed)
        self.ui_mode_status_combo = combo
        bar.addPermanentWidget(combo)

    def _sync_status_mode_switch(self, name):
        combo = getattr(self, "ui_mode_status_combo", None)
        if not _widget_alive(combo):
            return
        combo.blockSignals(True)
        combo.setCurrentText(name)
        combo.blockSignals(False)

    def _clear_stale_widget_refs(self):
        """Drop widget refs before deleting a rebuilt central widget."""
        for attr, value in list(vars(self).items()):
            if attr == "ui_mode_status_combo":
                continue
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
        try:
            with open(SETTINGS_FILE, "w", encoding="utf-8") as f:
                json.dump(self.settings, f, indent=2)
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
            ("Ctrl+M", self._toggle_ui_mode_shortcut),
            ("Esc", self._panic_stop),
        )
        for key, slot in shortcuts:
            sc = QShortcut(QKeySequence(key), self)
            sc.activated.connect(slot)

    def _toggle_ui_mode_shortcut(self):
        """Escape hatch for getting back from the literal OG Classic layout."""
        current = str(self.settings.get("ui_mode", "New")).lower()
        self._on_ui_mode_changed("New" if current == "classic" else "Classic")

    def _apply_theme(self, name: str):
        qss = THEMES.get(name, MONOCHROME_QSS)
        if str(self.settings.get("ui_mode", "New")).lower() == "classic":
            qss = qss + CLASSIC_QSS_PATCH
        app = QApplication.instance()
        if app is not None:
            app.setStyleSheet(qss)
        if hasattr(self, "tabs"):
            self.tabs.tabBar().update()
        self._apply_ui_mode()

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
            if os.path.exists(ALERT_SOUND):
                _play_sound_file(ALERT_SOUND)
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
        self.tabs.tabBar().update()


    # ---- OG UI builders copied from the original app_qt.py ----

    def _og_add_tab(self, widget, icon_name, label):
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

        light_pix = _tint_pixmap(raw, "#e4e4e7", size=18)
        dark_pix = _tint_pixmap(raw, "#111114", size=18)
        self.tabs.tabBar().icon_cache[idx] = (light_pix, dark_pix)
        return idx

    def _og_build_ui(self):
        # The OG layout owns its own spacing/tab sizing. Clear the New-mode
        # layout handle so mode helpers don't keep poking it.
        self._main_layout = None
        central = QWidget()
        self.setCentralWidget(central)
        layout = QHBoxLayout(central)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(6)

        # ---- preview (left) ----
        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(0, 0, 0, 0)
        self.preview_label = QLabel("Preview")
        self.preview_label.setMinimumSize(360, 270)
        self.preview_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview_label.setStyleSheet("background-color: #000; color: #fff;")
        self.preview_label.setScaledContents(False)
        self.preview_label.setMouseTracking(True)
        self.preview_label.installEventFilter(self)
        left_layout.addWidget(self.preview_label, 1)
        layout.addWidget(left, 3)

        # ---- tabbed controls (right) ----
        self.tabs = QTabWidget()
        self.tabs.setTabBar(CenteredTabBar())
        self.tabs.setMinimumWidth(480)
        self.tabs.currentChanged.connect(self._on_tab_changed)
        layout.addWidget(self.tabs, 1)

        self._og_add_tab(self._og_build_effects_tab(), "video_camera_front", "Effects / Studio")
        self._og_add_tab(self._og_build_gestures_tab(), "sign_language", "Gestures")
        self._og_add_tab(self._og_build_soundboard_tab(), "library_music", "Soundboard")
        self._og_add_tab(self._og_build_sound_assign_tab(), "tune", "Sound Assign")
        self._og_add_tab(self._og_build_settings_tab(), "settings", "Settings")
        self._og_add_tab(self._og_build_api_tab(), "api", "HTTP API")

    def _og_build_effects_tab(self):
        tab = QWidget()
        t = QVBoxLayout(tab)
        t.setContentsMargins(8, 8, 8, 8)
        t.setSpacing(6)

        cam_box = QFrame()
        cam_lay = QVBoxLayout(cam_box)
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
        self.stop_btn.clicked.connect(self._stop)
        row2.addWidget(self.start_btn)
        row2.addWidget(self.stop_btn)
        cam_lay.addLayout(row2)
        t.addWidget(cam_box)

        qx = QFrame()
        qx_lay = QVBoxLayout(qx)
        qx_lay.addWidget(QLabel("Quick Toggles"))
        for name in ("goku_teleport", "face_pixelate", "glitch"):
            row = QHBoxLayout()
            btn = QPushButton(f"{self.TOGGLE_LABELS[name]}: OFF")
            btn.clicked.connect(lambda _c=False, n=name: self._toggle_effect(n))
            row.addWidget(btn)
            if name == "face_pixelate":
                # Pixel block size dropdown (16/32/64) — updates preview live.
                row.addWidget(QLabel("Pixel size:"))
                self.pixel_size_combo = QComboBox()
                self.pixel_size_combo.addItems(["8", "16", "32", "64"])
                self.pixel_size_combo.setCurrentText("32")
                self.pixel_size_combo.currentTextChanged.connect(
                    self._on_pixel_size_changed)
                row.addWidget(self.pixel_size_combo)
            qx_lay.addLayout(row)
            self._toggle_buttons[name] = btn
        release_btn = QPushButton("Release All")
        release_btn.clicked.connect(self._release_all_effects)
        qx_lay.addWidget(release_btn)
        t.addWidget(qx)

        ov = QFrame()
        ov_lay = QVBoxLayout(ov)
        ov_lay.addWidget(QLabel("Overlay Effects"))
        for name in ("face_overlay", "full_overlay"):
            btn = QPushButton(f"{self.TOGGLE_LABELS[name]}: OFF")
            btn.clicked.connect(lambda _c=False, n=name: self._toggle_effect(n))
            ov_lay.addWidget(btn)
            self._toggle_buttons[name] = btn
        pick_btn = QPushButton("Pick Overlay Image")
        pick_btn.clicked.connect(self._pick_overlay_image)
        ov_lay.addWidget(pick_btn)
        # Live preview of the shared overlay image (Face Overlay / Full Overlay).
        # Vertical layout with a capped box: the pixmap never widens the panel,
        # and the caption wraps underneath instead of adding to the row width.
        ov_lay.addWidget(QLabel("Preview:"))
        self.overlay_preview_label = self._og_make_preview_label()
        ov_lay.addWidget(self.overlay_preview_label, 0, Qt.AlignmentFlag.AlignHCenter)
        self.overlay_caption = QLabel("No overlay image selected")
        self.overlay_caption.setWordWrap(True)
        self.overlay_caption.setAlignment(Qt.AlignmentFlag.AlignHCenter)
        ov_lay.addWidget(self.overlay_caption)
        fade_row = QHBoxLayout()
        fade_row.addWidget(QLabel("Fade seconds:"))
        self.fade_spin = QDoubleSpinBox()
        self.fade_spin.setRange(0.0, 10.0)
        self.fade_spin.setSingleStep(0.1)
        self.fade_spin.setValue(float(self.settings.get("fade_seconds", 1.0)))
        self.fade_spin.valueChanged.connect(self._on_fade_changed)
        fade_row.addWidget(self.fade_spin)
        fade_row.addStretch(1)
        ov_lay.addLayout(fade_row)
        t.addWidget(ov)

        # Transform PNG gets its own panel (toggle, image, size, anchor,
        # and its own fade) so it stays separate from the shared overlays.
        tx = QFrame()
        tx_lay = QVBoxLayout(tx)
        tx_lay.addWidget(QLabel("Transform PNG"))
        _tx_btn = QPushButton(f"{self.TOGGLE_LABELS['transform_png']}: OFF")
        _tx_btn.clicked.connect(
            lambda _c=False: self._toggle_effect("transform_png"))
        tx_lay.addWidget(_tx_btn)
        self._toggle_buttons["transform_png"] = _tx_btn
        transform_pick_btn = QPushButton("Pick Transform Image")
        transform_pick_btn.clicked.connect(self._pick_transform_image)
        tx_lay.addWidget(transform_pick_btn)
        # Live preview of the Transform PNG image (separate slot from the
        # shared overlay image). Fixed-size box, caption below, so picking
        # an image never changes the panel width.
        tx_lay.addWidget(QLabel("Preview:"))
        self.transform_preview_label = self._og_make_preview_label()
        tx_lay.addWidget(self.transform_preview_label, 0, Qt.AlignmentFlag.AlignHCenter)
        self.transform_caption = QLabel("No transform image selected")
        self.transform_caption.setWordWrap(True)
        self.transform_caption.setAlignment(Qt.AlignmentFlag.AlignHCenter)
        tx_lay.addWidget(self.transform_caption)
        # Transform PNG size: multiplier on the silhouette fit (100% = as-is).
        size_row = QHBoxLayout()
        size_row.addWidget(QLabel("Transform PNG size:"))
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
        self.transform_size_spin.setFixedWidth(72)
        size_row.addWidget(self.transform_size_spin)
        tx_lay.addLayout(size_row)
        self.transform_size_slider.valueChanged.connect(self._on_transform_size_changed)
        self.transform_size_spin.valueChanged.connect(self._on_transform_size_changed)
        # Anchor override + live indicator. Auto: silhouette touches no
        # frame edge = standing -> bottom; touches any edge = sitting ->
        # middle. Manual Bottom/Middle override the guess.
        anchor_row = QHBoxLayout()
        anchor_row.addWidget(QLabel("Anchor:"))
        self.transform_anchor_combo = QComboBox()
        self.transform_anchor_combo.addItem("Auto", "auto")
        self.transform_anchor_combo.addItem("Bottom (standing)", "bottom")
        self.transform_anchor_combo.addItem("Middle (sitting)", "middle")
        _amode = str(self.settings.get("transform_anchor_mode", "auto"))
        _idx = self.transform_anchor_combo.findData(_amode)
        if _idx >= 0:
            self.transform_anchor_combo.setCurrentIndex(_idx)
        self.transform_anchor_combo.currentIndexChanged.connect(
            self._on_transform_anchor_changed)
        anchor_row.addWidget(self.transform_anchor_combo, 1)
        tx_lay.addLayout(anchor_row)
        self.transform_anchor_label = QLabel("Anchor: no person detected")
        self.transform_anchor_label.setWordWrap(True)
        tx_lay.addWidget(self.transform_anchor_label)
        # Manual drag position: X/Y offset in frame pixels applied on top of
        # the auto-computed placement, so you can move the PNG wherever you
        # want (including partially off-screen).
        offset_row = QHBoxLayout()
        offset_row.addWidget(QLabel("Position X:"))
        self.transform_offset_x_spin = QSpinBox()
        self.transform_offset_x_spin.setRange(-4096, 4096)
        self.transform_offset_x_spin.setSingleStep(10)
        self.transform_offset_x_spin.setValue(int(
            self.settings.get("transform_offset_x", 0)))
        self.transform_offset_x_spin.setFixedWidth(90)
        offset_row.addWidget(self.transform_offset_x_spin)
        offset_row.addWidget(QLabel("Position Y:"))
        self.transform_offset_y_spin = QSpinBox()
        self.transform_offset_y_spin.setRange(-4096, 4096)
        self.transform_offset_y_spin.setSingleStep(10)
        self.transform_offset_y_spin.setValue(int(
            self.settings.get("transform_offset_y", 0)))
        self.transform_offset_y_spin.setFixedWidth(90)
        offset_row.addWidget(self.transform_offset_y_spin)
        reset_btn = QPushButton("Reset position")
        reset_btn.setFixedWidth(100)
        reset_btn.clicked.connect(self._on_transform_offset_reset)
        offset_row.addWidget(reset_btn)
        offset_row.addStretch(1)
        tx_lay.addLayout(offset_row)
        self.transform_offset_x_spin.valueChanged.connect(
            self._on_transform_offset_changed)
        self.transform_offset_y_spin.valueChanged.connect(
            self._on_transform_offset_changed)
        # Transform PNG's own fade, independent of the shared overlay fade.
        tx_fade_row = QHBoxLayout()
        tx_fade_row.addWidget(QLabel("Fade seconds:"))
        self.transform_fade_spin = QDoubleSpinBox()
        self.transform_fade_spin.setRange(0.0, 10.0)
        self.transform_fade_spin.setSingleStep(0.1)
        self.transform_fade_spin.setValue(float(
            self.settings.get("transform_fade_seconds",
                              self.settings.get("fade_seconds", 0.45))))
        self.transform_fade_spin.valueChanged.connect(self._on_transform_fade_changed)
        tx_fade_row.addWidget(self.transform_fade_spin)
        tx_fade_row.addStretch(1)
        tx_lay.addLayout(tx_fade_row)
        t.addWidget(tx)

        bg = QFrame()
        bg_lay = QVBoxLayout(bg)
        bg_lay.addWidget(QLabel("Background"))
        bg_btn = QPushButton("Recapture Background")
        bg_btn.clicked.connect(self._request_bg_capture)
        bg_lay.addWidget(bg_btn)
        # Live preview of the captured background snapshot used as the plate
        # behind the person for Goku/Glitch and Transform PNG. Fixed-size
        # box so recapture never changes the panel width.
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

        plug = QFrame()
        plug_lay = QVBoxLayout(plug)
        plug_lay.addWidget(QLabel("Plugins / Scripts"))
        import_btn = QPushButton("Import Script (.py)")
        import_btn.clicked.connect(self._import_script)
        plug_lay.addWidget(import_btn)
        self.effects_label = QLabel(f"Effects: {len(self.effect_names)} loaded")
        plug_lay.addWidget(self.effects_label)
        t.addWidget(plug)

        log_box = QFrame()
        log_lay = QVBoxLayout(log_box)
        log_lay.addWidget(QLabel("Status"))
        self.status_text = QTextEdit()
        self.status_text.setReadOnly(True)
        log_lay.addWidget(self.status_text, 1)
        t.addWidget(log_box, 1)
        return tab

    def _og_build_gestures_tab(self):
        tab = QWidget()
        t = QVBoxLayout(tab)
        t.setContentsMargins(8, 8, 8, 8)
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
            lay.addWidget(QLabel(title))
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

    def _og_build_api_tab(self):
        tab = QWidget()
        t = QVBoxLayout(tab)
        t.setContentsMargins(8, 8, 8, 8)
        info = QLabel(
            f"HTTP API on http://127.0.0.1:{API_PORT}\n\n"
            "GET  /                    → health check\n"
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
            "background-color: #000; color: #aaa; border: 1px solid #444;")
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
            label.setPixmap(self._og_scaled_pixmap(img))
            size = f"{img.shape[1]}x{img.shape[0]}"
            caption.setText(f"{self._og_short_display_name(path)} ({size})")

        _show(self.overlay_preview_label, self.overlay_caption,
              self._load_image_slot("face_overlay", "overlay_img"),
              self.overlay_path, "No overlay image selected")
        _show(self.transform_preview_label, self.transform_caption,
              self._load_image_slot("transform_png", "transform_img"),
              self.transform_path, "No transform image selected")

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

        light_pix = _tint_pixmap(raw, "#e4e4e7", size=18)
        dark_pix = _tint_pixmap(raw, "#111114", size=18)
        self.tabs.tabBar().icon_cache[idx] = (light_pix, dark_pix)
        return idx

    def _build_ui(self):
        mode = str(self.settings.get("ui_mode", "New"))
        if mode.lower() == "classic":
            self._og_build_ui()
            return
        central = QWidget()
        self.setCentralWidget(central)
        layout = QHBoxLayout(central)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(6)
        self._main_layout = layout

        # ---- preview (left) ----
        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(0, 0, 0, 0)
        self.preview_label = QLabel("Preview")
        self.preview_label.setMinimumSize(320, 240)
        self.preview_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview_label.setStyleSheet("background-color: #000; color: #fff;")
        self.preview_label.setScaledContents(False)
        self.preview_label.setMouseTracking(True)
        self.preview_label.installEventFilter(self)
        left_layout.addWidget(self.preview_label, 1)
        layout.addWidget(left, 4)

        # ---- tabbed controls (right) ----
        self.tabs = QTabWidget()
        self.tabs.setTabBar(CenteredTabBar())
        # Content wraps inside scroll panes, so this can stay compact.
        self.tabs.setMinimumWidth(430)
        self.tabs.setMaximumWidth(560)
        self.tabs.setUsesScrollButtons(False)
        self.tabs.setDocumentMode(True)
        self.tabs.tabBar().setExpanding(True)
        self.tabs.tabBar().setElideMode(Qt.TextElideMode.ElideRight)
        self.tabs.currentChanged.connect(self._on_tab_changed)
        layout.addWidget(self.tabs, 3)

        self._add_tab(self._build_effects_tab(), "video_camera_front", "Effects")
        self._add_tab(self._build_gestures_tab(), "sign_language", "Gestures")
        self._add_tab(self._build_soundboard_tab(), "library_music", "Sounds")
        self._add_tab(self._build_sound_assign_tab(), "tune", "Assign")
        self._add_tab(self._build_presets_tab(), "settings", "Presets")
        self._add_tab(self._build_settings_tab(), "settings", "Settings")
        self._add_tab(self._build_api_tab(), "api", "HTTP API")

    def _apply_ui_mode(self):
        mode = str(self.settings.get("ui_mode", "New"))
        classic = mode.lower() == "classic"
        if getattr(self, "_main_layout", None) is not None:
            # Classic uses the older roomier spacing; New keeps it tight.
            if classic:
                self._main_layout.setContentsMargins(6, 6, 6, 6)
                self._main_layout.setSpacing(6)
            else:
                self._main_layout.setContentsMargins(6, 6, 6, 6)
                self._main_layout.setSpacing(6)
        if hasattr(self, "tabs"):
            if classic:
                # Classic is the literal OG UI, so the OG builder's tab sizes
                # and scroll behavior stay as they were.
                return
            else:
                self.tabs.setMinimumWidth(430)
                self.tabs.setMaximumWidth(560)
                self.tabs.setUsesScrollButtons(False)
                self.tabs.tabBar().setExpanding(True)
                self.tabs.tabBar().setUsesScrollButtons(False)
                self.tabs.tabBar().setElideMode(Qt.TextElideMode.ElideRight)
                # Compact tabs so all 7 fit without the awkward scroll arrows.
                self.tabs.tabBar().setStyleSheet(
                    "QTabBar::tab { min-width: 0px; min-height: 24px; padding: 3px 6px; margin-right: 1px; border-radius: 9px; font-size: 9px; }")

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
        self.stop_btn.clicked.connect(self._stop)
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
        for name in ("goku_teleport", "face_pixelate", "glitch"):
            btn = QPushButton(f"{self.TOGGLE_LABELS[name]}: OFF")
            btn.clicked.connect(lambda _c=False, n=name: self._toggle_effect(n))
            row.addWidget(btn)
            self._toggle_buttons[name] = btn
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

        # Transform PNG gets its own panel (toggle, image, size, anchor,
        # and its own fade) so it stays separate from the shared overlays.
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
            self.settings.get("transform_fade_seconds",
                              self.settings.get("fade_seconds", 0.45))))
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
        bg_top.addLayout(bg_side, 1)
        bg_lay.addLayout(bg_top)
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

            mode_cb = QComboBox()
            mode_cb.addItems(TRIGGER_MODES)
            mode_cb.setCurrentText(binding.get("mode", "hold"))
            mode_cb.setToolTip(f"Trigger mode for {g}")
            mode_cb.currentTextChanged.connect(
                lambda txt, gg=g: self._set_binding(gg, mode=txt))
            table.setCellWidget(row, 1, mode_cb)

            effect_cb = QComboBox()
            effect_cb.addItems(effect_values)
            effect_cb.setCurrentText(binding.get("efffect", "(None)"))
            effect_cb.setToolTip(f"Effect for {g}")
            effect_cb.currentTextChanged.connect(
                lambda txt, gg=g: self._set_binding(gg, effect=txt))
            table.setCellWidget(row, 2, effect_cb)

            status_item = QTableWidgetItem("○")
            status_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            status_item.setForeground(QColor("#999999"))
            table.setItem(row, 3, status_item)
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
            lay.addWidget(QLabel(title))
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
        row = QHBoxLayout()
        row.addWidget(QLabel("UI mode:"))
        self.ui_mode_combo = QComboBox()
        self.ui_mode_combo.addItems(["New", "Classic"])
        self.ui_mode_combo.setCurrentText(str(self.settings.get("ui_mode", "New")))
        row.addWidget(self.ui_mode_combo, 1)
        lay.addLayout(row)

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
        self.ui_mode_combo.currentTextChanged.connect(self._on_ui_mode_changed)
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

    def _on_theme_changed(self, name):
        self.settings["theme"] = name
        self._save_settings()
        self._apply_theme(name)
        self._log(f"Theme switched to {name}")

    def _on_ui_mode_changed(self, name):
        self.settings["ui_mode"] = name
        self._save_settings()
        self._sync_status_mode_switch(name)
        # Classic is a literal rebuild from the OG UI code, so we need a fresh
        # widget tree when switching modes. Taking the central widget out and
        # rebuilding is easier than trying to mutate every row in place.
        self._clear_stale_widget_refs()
        old = self.takeCentralWidget()
        if old is not None:
            old.deleteLater()
        self._toggle_buttons = {}
        self._gesture_status_items = {}
        self._build_ui()
        self._apply_theme(str(self.settings.get("theme", "Monochrome")))
        self._sync_controls_from_settings()
        self._refresh_image_previews()
        self._refresh_background_preview(self.state.get("background"))
        self._log(f"UI mode switched to {name}")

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
            tx_eff = self.loader.instances.get("transform_png")
            if tx_eff is not None:
                if hasattr(tx_eff, "size_scale"):
                    tx_eff.size_scale = max(50, min(300, int(
                        self.settings.get("transform_size_percent", 100)))) / 100.0
                if hasattr(tx_eff, "anchor_mode"):
                    tx_eff.anchor_mode = str(self.settings.get("transform_anchor_mode", "auto"))
                if hasattr(tx_eff, "fade_seconds"):
                    tx_eff.fade_seconds = float(self.settings.get(
                        "transform_fade_seconds", self.settings.get("fade_seconds", 0.45)))
                if hasattr(tx_eff, "set_manual_offset"):
                    tx_eff.set_manual_offset(int(self.settings.get("transform_offset_x", 0)),
                                             int(self.settings.get("transform_offset_y", 0)))
                if hasattr(tx_eff, "_placement"):
                    tx_eff._placement = None

            for attr, setter in (("overlay_path", self._set_overlay_image),
                                 ("transform_path", self._set_transform_image)):
                image_path = payload.get(attr)
                if image_path and os.path.exists(image_path):
                    setter(image_path, source=" (preset)")
                else:
                    setattr(self, attr, None)
                    if image_path:
                        self._log(f"Preset image missing: {image_path}")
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
                      "transform_fade_seconds", self.settings.get("fade_seconds", 0.45))))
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
            dst = os.path.join(EFFECTS_DIR, os.path.basename(path))
            with open(path, "r", encoding="utf-8") as src, \
                    open(dst, "w", encoding="utf-8") as out:
                out.write(src.read())
            self._refresh_effects_list()
            self._log(f"Imported {os.path.basename(path)}")
        except Exception as exc:
            self._warn_popup("Import failed", str(exc))

    def _toggle_effect(self, effect_name: str):
        """Toggle an effect on/off (button text syncs via the poll timer)."""
        if effect_name not in self.loader.instances:
            self._log(f"Effect '{effect_name}' not found")
            return
        new_state = not self.forced_effects.get(effect_name, False)
        self.forced_effects[effect_name] = new_state
        self._log(f"{effect_name}: {'ON' if new_state else 'OFF'}")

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
            "background-color: #000; color: #aaa; border: 1px solid #444;")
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
        """Repaint previews using the widget sizes for the active UI mode."""
        if str(self.settings.get("ui_mode", "New")).lower() == "classic":
            self._og_refresh_image_previews()
            return
        def _show(label, caption, img, path, empty_text):
            if not _widget_alive(label) or not _widget_alive(caption):
                return
            if img is None:
                label.clear()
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
              self.overlay_path, "No overlay")
        _show(self.transform_preview_label, self.transform_caption,
              self._load_image_slot("transform_png", "transform_img"),
              self.transform_path, "No transform image")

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

    def _set_transform_image(self, path: str, source: str = ""):
        """Set ONLY the Transform PNG character image.

        Deliberately separate from ``_set_overlay_image`` above: the shared
        overlay image drives Face Overlay / Full Overlay (``overlay_img``),
        while this drives Transform PNG via its own ``transform_img`` slot.
        Picking one never changes the other.
        """
        try:
            img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
            if img is None:
                self._log(f"Failed to load transform image: {path}")
                return
            eff = self.loader.instances.get("transform_png")
            if eff is not None:
                eff.transform_img = img
                # force a fresh silhouette placement on the next activation
                if hasattr(eff, "_placement"):
                    eff._placement = None
            self.transform_path = path
            self._refresh_image_previews()
            self._log(f"Transform image set{source}: {os.path.basename(path)}")
        except Exception as exc:
            self._log(f"Error loading transform image: {exc}")

    def _pick_transform_image(self):
        path, _filt = QFileDialog.getOpenFileName(
            self, "Pick transform image", str(Path.home()),
            "Transparent PNG (*.png);;Image files (*.png *.jpg *.jpeg *.bmp *.gif);;All files (*)")
        if path:
            self._set_transform_image(path)

    def _on_transform_size_changed(self, value):
        """Apply the Transform PNG size multiplier (live + saved)."""
        pct = max(50, min(300, int(value)))
        self.settings["transform_size_percent"] = pct
        self._save_settings()
        eff = self.loader.instances.get("transform_png")
        if eff is not None and hasattr(eff, "size_scale"):
            eff.size_scale = pct / 100.0
            # Recompute placement next frame so the change shows immediately.
            if hasattr(eff, "_placement"):
                eff._placement = None
        # keep slider and spinbox in sync without recursing
        slider = getattr(self, "transform_size_slider", None)
        spin = getattr(self, "transform_size_spin", None)
        for widget in (slider, spin):
            if widget is not None and widget.value() != pct:
                widget.blockSignals(True)
                widget.setValue(pct)
                widget.blockSignals(False)
        self._log(f"Transform PNG size set to {pct}%")

    def _on_transform_anchor_changed(self, index):
        """Apply the manual Transform PNG anchor override (live + saved)."""
        combo = getattr(self, "transform_anchor_combo", None)
        if combo is None:
            return
        mode = combo.itemData(index) if 0 <= index < combo.count() else None
        if mode not in ("auto", "bottom", "middle"):
            mode = "auto"
        self.settings["transform_anchor_mode"] = mode
        self._save_settings()
        eff = self.loader.instances.get("transform_png")
        if eff is not None and hasattr(eff, "anchor_mode"):
            eff.anchor_mode = mode
            # Recompute placement next frame so the change shows immediately.
            if hasattr(eff, "_placement"):
                eff._placement = None
            # Show the override right away, even if the effect is idle.
            if mode in ("bottom", "middle"):
                eff._feet = mode
                eff.anchor_status = f"Anchor: {mode} (manual override)"
                label = getattr(self, "transform_anchor_label", None)
                if _widget_alive(label):
                    label.setText(eff.anchor_status)
                self.state["transform_status"] = eff.anchor_status
        self._log(f"Transform PNG anchor set to {mode}")

    def _on_transform_offset_changed(self, value):
        """Apply a manual X/Y offset to the Transform PNG placement (live + saved)."""
        eff = self.loader.instances.get("transform_png")
        if eff is None or not hasattr(eff, "set_manual_offset"):
            return
        x = int(self.transform_offset_x_spin.value())
        y = int(self.transform_offset_y_spin.value())
        eff.set_manual_offset(x, y)
        self.settings["transform_offset_x"] = x
        self.settings["transform_offset_y"] = y
        self._save_settings()
        # Recompute placement next frame so dragging shows immediately.
        if hasattr(eff, "_placement"):
            eff._placement = None

    def _on_transform_offset_reset(self):
        """Reset the manual Transform PNG offset to (0, 0)."""
        self.transform_offset_x_spin.blockSignals(True)
        self.transform_offset_y_spin.blockSignals(True)
        self.transform_offset_x_spin.setValue(0)
        self.transform_offset_y_spin.setValue(0)
        self.transform_offset_x_spin.blockSignals(False)
        self.transform_offset_y_spin.blockSignals(False)
        eff = self.loader.instances.get("transform_png")
        if eff is not None and hasattr(eff, "set_manual_offset"):
            eff.set_manual_offset(0.0, 0.0)
            self.settings["transform_offset_x"] = 0
            self.settings["transform_offset_y"] = 0
            self._save_settings()
            if hasattr(eff, "_placement"):
                eff._placement = None
        self._log("Transform PNG position reset to (0, 0)")

    # ------------------------------------------------------------------ drag to reposition Transform PNG on the live preview
    def eventFilter(self, obj, event):
        """Lets you drag the Transform PNG on the camera preview to place it
        wherever you want. The drag delta is mapped from scaled preview
        pixels back to original frame pixels and stored as the manual
        offset, so it applies to both the preview and the camera output.
        """
        preview = getattr(self, "preview_label", None)
        if _widget_alive(preview) and obj is preview:
            et = event.type()
            if et == QEvent.Type.MouseButtonPress and event.button() == Qt.MouseButton.LeftButton:
                eff = self.loader.instances.get("transform_png")
                if eff is None:
                    return super().eventFilter(obj, event)
                self._dragging_tx = True
                self._drag_start_label_pos = event.position()
                self._drag_offset_start = eff.manual_offset
                self.preview_label.setCursor(Qt.CursorShape.SizeAllCursor)
                event.accept()
                return True
            elif et == QEvent.Type.MouseMove and self._dragging_tx:
                eff = self.loader.instances.get("transform_png")
                if eff is None:
                    self._dragging_tx = False
                    self.preview_label.setCursor(Qt.CursorShape.ArrowCursor)
                    return super().eventFilter(obj, event)
                cur = event.position()
                start = self._drag_start_label_pos
                dx_label = cur.x() - start.x()
                dy_label = cur.y() - start.y()
                # Map label-px delta back to original-frame px.
                label_size = self.preview_label.size()
                fw, fh = self._last_frame_size
                if fw > 0 and fh > 0 and label_size.width() > 0 and label_size.height() > 0:
                    scale = min(label_size.width() / fw, label_size.height() / fh)
                    dx_frame = dx_label / scale if scale > 0 else 0.0
                    dy_frame = dy_label / scale if scale > 0 else 0.0
                else:
                    dx_frame = dy_frame = 0.0
                new_x = self._drag_offset_start[0] + dx_frame
                new_y = self._drag_offset_start[1] + dy_frame
                eff.set_manual_offset(new_x, new_y)
                # Keep the X/Y spin boxes in sync (signals blocked so we don't recurse).
                self.transform_offset_x_spin.blockSignals(True)
                self.transform_offset_y_spin.blockSignals(True)
                self.transform_offset_x_spin.setValue(int(new_x))
                self.transform_offset_y_spin.setValue(int(new_y))
                self.transform_offset_x_spin.blockSignals(False)
                self.transform_offset_y_spin.blockSignals(False)
                self.settings["transform_offset_x"] = int(new_x)
                self.settings["transform_offset_y"] = int(new_y)
                self._save_settings()
                # Force re-capture on the next active frame so the new offset shows.
                if hasattr(eff, "_placement"):
                    eff._placement = None
                event.accept()
                return True
            elif et == QEvent.Type.MouseButtonRelease and event.button() == Qt.MouseButton.LeftButton:
                if self._dragging_tx:
                    self._dragging_tx = False
                    self.preview_label.setCursor(Qt.CursorShape.ArrowCursor)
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
        """Apply Transform PNG's own fade (independent of the overlays)."""
        val = max(0.0, float(value))
        self.settings["transform_fade_seconds"] = val
        self._save_settings()
        eff = self.loader.instances.get("transform_png")
        if eff is not None and hasattr(eff, "fade_seconds"):
            eff.fade_seconds = val
        self._log(f"Transform PNG fade seconds set to {val}")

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

        self.worker = AyecamWorker(self.state)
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
            self._stop()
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
        name = time.strftime("ayecam_%Y-%m-%d_%H-%M-%S.png")
        out_path = os.path.join(shots_dir, name)

        ok = cv2.imwrite(out_path, frame_copy)
        if ok:
            self._log(f"Screenshot saved: {out_path}")
        else:
            self._log("Could not save screenshot (idk why).")

    def _stop(self):
        self.state["stop_event"].set()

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

    def _on_worker_finished(self):
        if self.worker_thread is not None:
            self.worker_thread.quit()
            self.worker_thread.wait(3000)
            self.worker_thread = None
        self.worker = None
        self._running = False
        for attr, enabled in (("start_btn", True), ("stop_btn", False),
                              ("cam_combo", True), ("refresh_cam_btn", True)):
            widget = getattr(self, attr, None)
            if _widget_alive(widget):
                widget.setEnabled(enabled)

    # ------------------------------------------------------------------ UI poll (33 ms)

    def _poll_ui(self):
        _prune_sound_procs()
        st = self.state
        with st["frame_lock"]:
            frame = st["latest_preview"]
            counter = st["frame_counter"]
            frame_copy = None if frame is None else frame.copy()
        preview = getattr(self, "preview_label", None)
        if (frame_copy is not None and counter != self._last_shown_counter
                and _widget_alive(preview)):
            self._last_shown_counter = counter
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
            preview.setPixmap(pix)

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
                    _tx = self.loader.instances.get("transform_png")
                    text = getattr(_tx, "anchor_status", None) if _tx is not None else None
                except Exception:
                    text = None
            if text and anchor_label.text() != text:
                anchor_label.setText(text)

        # sync toggle button labels with forced_effects (also covers API toggles)
        for name, btn in list(self._toggle_buttons.items()):
            if not _widget_alive(btn):
                continue
            on = bool(self.forced_effects.get(name, False))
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
        qt = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def _send_json(self, code, obj):
                body = json.dumps(obj).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def _send_text(self, code, text):
                body = text.encode()
                self.send_response(code)
                self.send_header("Content-Type", "text/plain; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def _route(self):
                parsed = urllib.parse.urlparse(self.path)
                return parsed.path, urllib.parse.parse_qs(parsed.query)

            def do_GET(self):
                path, _qs = self._route()
                qt.api_signal.emit(f"GET {self.path}")
                if path == "/":
                    self._send_text(200, "Ayecam API OK")
                elif path == "/api/status":
                    self._send_json(200, {
                        "status": "ok",
                        "running": bool(qt._running),
                        "camera": qt.state.get("camera_index"),
                        "vcam_device": qt.state.get("vcam_device"),
                        "selector_mode": qt.state.get("selector_mode"),
                        "active_effects": [n for n, on in qt.forced_effects.items() if on],
                        "effects": sorted(qt.loader.instances.keys()),
                        "sounds": sorted(qt.sounds.keys()),
                    })
                elif path == "/api/effects":
                    self._send_json(200, {
                        n: bool(qt.forced_effects.get(n, False))
                        for n in sorted(qt.loader.instances.keys())
                    })
                elif path == "/api/sounds":
                    self._send_json(200, dict(qt.sounds))
                elif path == "/api/gestures":
                    self._send_json(200, qt.bindings)
                else:
                    self._send_json(404, {"error": "not found", "path": path})

            def do_POST(self):
                path, qs = self._route()
                qt.api_signal.emit(f"POST {self.path}")
                if path == "/api/sounds/stop":
                    _stop_all_sounds()
                    self._send_json(200, {"stopped": True})
                    return
                if path.startswith("/api/effect/"):
                    name = urllib.parse.unquote(path[len("/api/effect/"):]).strip("/")
                    if name not in qt.loader.instances:
                        self._send_json(404, {"error": f"unknown effect: {name}"})
                        return
                    desired = None
                    active_vals = qs.get("active", [])
                    if active_vals:
                        desired = active_vals[0].lower() in ("1", "true", "on", "yes")
                    length = int(self.headers.get("Content-Length") or 0)
                    if length > 0:
                        try:
                            body = json.loads(self.rfile.read(length).decode() or "{}")
                            if "active" in body:
                                desired = bool(body["active"])
                        except Exception:
                            pass
                    if desired is None:
                        desired = not qt.forced_effects.get(name, False)
                    qt.forced_effects[name] = desired
                    qt.log_signal.emit(f"API effect {name}: {'ON' if desired else 'OFF'}")
                    self._send_json(200, {"effect": name, "active": bool(desired)})
                    return
                if path.startswith("/api/sound/"):
                    name = urllib.parse.unquote(path[len("/api/sound/"):]).strip("/")
                    sound_path = qt.sounds.get(name)
                    if not sound_path:
                        self._send_json(404, {"error": f"unknown sound: {name}"})
                        return
                    played = _play_sound_file(sound_path)
                    qt.log_signal.emit(f"API sound played: {name}")
                    self._send_json(200 if played else 500,
                                    {"sound": name, "playing": bool(played)})
                    return
                self._send_json(404, {"error": "not found", "path": path})

        try:
            self.http_server = ThreadingHTTPServer(("127.0.0.1", API_PORT), Handler)
            threading.Thread(target=self.http_server.serve_forever, daemon=True).start()
            self._log(f"HTTP API listening on http://127.0.0.1:{API_PORT}")
        except OSError as exc:
            self._log(f"WARNING: HTTP API unavailable ({exc})")

    # ------------------------------------------------------------------ shutdown

    def closeEvent(self, event):
        self.state["stop_event"].set()
        _stop_all_sounds()
        self._save_window_geometry()
        if self.http_server is not None:
            server = self.http_server
            threading.Thread(target=server.shutdown, daemon=True).start()
            self.http_server = None
        super().closeEvent(event)


def main():
    app = QApplication(sys.argv)
    app.setStyleSheet(MONOCHROME_QSS)
    win = AyecamQt()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
