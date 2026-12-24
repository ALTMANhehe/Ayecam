#!/usr/bin/env python3
"""Ayecam — Webcam Effects Studio (PyQt6)

Qt desktop studio: MediaPipe worker,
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
    QListWidget, QListWidgetItem, QScrollArea, QCheckBox, QTabBar, QStyle, QStyleOptionTab, QToolTip, QButtonGroup,
    QDoubleSpinBox, QSpinBox, QSlider, QColorDialog, QMessageBox,
    QHeaderView, QSizePolicy,
)
from PyQt6.QtGui import (
    QIcon, QImage, QPixmap, QPainter, QColor, QPalette,
    QDesktopServices, QShortcut, QKeySequence,
)
from PyQt6.QtCore import Qt, QTimer, pyqtSignal, QThread, QObject, QEvent, QRect, QPoint, QByteArray, QUrl, QSize
from PyQt6 import sip

sys.path.insert(0, str(Path(__file__).resolve().parent))
from app_config import (
    HERE, WRITABLE_DIR as _CFG_WRITABLE_DIR, EFFECTS_DIR, GESTURES_FILE,
    BUILT_IN_GESTURES, TRIGGER_MODES,
    MODEL_HAND, MODEL_SEG, MODEL_FACE,
    GESTURE_HOLD_SECONDS, GESTURE_RELEASE_SECONDS,
    BG_COUNTDOWN_SECONDS, BG_CAPTURE_FRAMES,
)
from effects_loader import EffectLoader
from gestures import (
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
SOUNDS_FILE = os.path.join(WRITABLE_DIR, "sounds.json")
SETTINGS_FILE = os.path.join(WRITABLE_DIR, "settings.json")
PRESETS_FILE = os.path.join(WRITABLE_DIR, "presets.json")
API_PORT = 8765
ALERT_SOUND = os.path.join(HERE, "sounds", "alert-6-by-vj.mp3")

from ui_themes import (
    BLUE_QSS, CHRISTMAS_DARK_QSS, CLASSIC_QSS_PATCH, DEFAULT_CUSTOM_COLORS,
    MONOCHROME_QSS, NOCTALIA_QSS, THEMES, _build_custom_qss, _contrast_text,
    _normalize_hex_color,
)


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
        "theme": "Graphite",
        "custom_theme": {
            "bg": "#131214",
            "surface": "#262527",
            "text": "#D6D5D6",
            "accent": "#ACABAD",
            "border": "#302E31",
        },
        "width": 640,
        "height": 480,
        "fps": 30,
        "camera_index": 0,
        "vcam_device": _find_vcam_device(),
        "selector_mode": "preview",          # "preview" | "greenscreen"
        "chroma_similarity": 0.35,           # 0..1
        "gestures_enabled": True,            # enable/disable hand gesture effects
        "air_draw_enabled": False,           # pinch-to-draw overlay
        "air_draw_mode": "draw",            # draw | erase
        "air_draw_color": (255, 255, 255),   # stroke color (R,G,B)
        "air_draw_thickness": 4,             # stroke/eraser thickness (px)
        "air_draw_enabled": False,           # pinch-to-draw overlay
        "air_draw_mode": "draw",            # draw | erase
        "air_draw_color": (255, 255, 255),   # stroke color (R,G,B)
        "air_draw_thickness": 4,             # stroke/eraser thickness (px)
        "chroma_key_rgb": [0, 255, 0],
        "fade_seconds": 1.0,
        "transform_fade_seconds": 0.45,      # legacy single-PNG fade (migrated)
        "add_png_fade_seconds": 0.45,        # Add PNG fade (s)
        "transform_size_percent": 100,       # legacy single-PNG size
        "transform_anchor_mode": "auto",     # legacy single-PNG anchor
        "transform_offset_x": 0,             # legacy single-PNG offset
        "transform_offset_y": 0,             # legacy single-PNG offset
        "add_pngs": [],                      # [{path,size_pct,anchor_mode,offset_x,offset_y}]
        "extensions": [],                    # scripts added from the Extensions tab
        "uploads": [],                       # every image the user has uploaded
        "window_geometry": None,             # saved main-window size/position
        "preview_mirrored": False,           # preview-only mirror toggle
        # Text overlay (topmost, draggable) — saved to settings.json.
        "text_overlay_text": "",             # text string
        "text_overlay_size": 32,             # font size px
        "text_overlay_color": [255, 255, 255],   # RGB
        "text_overlay_font": "",             # font family ("" = PIL default)
        "text_overlay_bold": False,
        "text_overlay_italic": False,
        "text_overlay_shadow": False,
        "text_overlay_align": "left",
        "text_overlay_pos_x": 0,             # frame-pixel offset from top-left
        "text_overlay_pos_y": 0,
    }
    try:
        if os.path.exists(SETTINGS_FILE):
            with open(SETTINGS_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict):
                defaults.update(data)
    except Exception:
        pass

    # Normalize Add PNG settings
    try:
        defaults["add_png_fade_seconds"] = max(0.0, float(defaults.get(
            "add_png_fade_seconds", defaults.get("transform_fade_seconds", 0.45))))
    except (TypeError, ValueError):
        defaults["add_png_fade_seconds"] = 0.45
    try:
        defaults["transform_size_percent"] = max(10, min(300, int(defaults.get("transform_size_percent", 100))))
    except (TypeError, ValueError):
        defaults["transform_size_percent"] = 100
    if defaults.get("transform_anchor_mode") not in ("auto", "bottom", "middle", "none"):
        defaults["transform_anchor_mode"] = "auto"
    for _k in ("transform_offset_x", "transform_offset_y"):
        try:
            defaults[_k] = int(defaults.get(_k, 0))
        except (TypeError, ValueError):
            defaults[_k] = 0
    norm_pngs = []
    if isinstance(defaults.get("add_pngs"), list):
        for it in defaults["add_pngs"]:
            if not isinstance(it, dict):
                continue
            p = it.get("path")
            if not isinstance(p, str) or not p:
                continue
            try:
                pct = max(10, min(300, int(it.get("size_pct", 100))))
            except (TypeError, ValueError):
                pct = 100
            anchor = str(it.get("anchor_mode", "auto"))
            if anchor not in ("auto", "bottom", "middle", "none"):
                anchor = "auto"
            try:
                ox = int(it.get("offset_x", 0))
            except (TypeError, ValueError):
                ox = 0
            try:
                oy = int(it.get("offset_y", 0))
            except (TypeError, ValueError):
                oy = 0
            norm_pngs.append({
                "path": p,
                "size_pct": pct,
                "anchor_mode": anchor,
                "offset_x": ox,
                "offset_y": oy,
            })
    defaults["add_pngs"] = norm_pngs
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


# ---------------------------------------------------------------------------
# capture / MediaPipe worker (port of AyecamApp._worker + _process_frame)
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
                hint = ""
                try:
                    import platform_layer as _pl
                    if _pl.IS_WINDOWS:
                        hint = (" Install OBS Studio and start OBS Virtual Camera, then restart Ayecam. "
                                "In Discord choose 'OBS Virtual Camera' as the camera.")
                except Exception:
                    pass
                self._log(f"WARNING: virtual camera unavailable ({exc}) — running preview only.{hint}")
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

    def _air_draw_erase_at(self, st, pt, radius):
        if pt is None:
            return
        r2 = float(radius) * float(radius)
        new_strokes = []
        for stroke in (st.get("air_draw_strokes") or []):
            if isinstance(stroke, dict):
                pts = list(stroke.get("points") or [])
                meta = {k: v for k, v in stroke.items() if k != "points"}
            else:
                pts = list(stroke or [])
                meta = {"color": (255, 255, 255), "thickness": 4}
            if not pts:
                continue
            chunk = []
            for x, y in pts:
                dx = float(x - pt[0]); dy = float(y - pt[1])
                if (dx * dx + dy * dy) <= r2:
                    if len(chunk) >= 2:
                        ns = dict(meta); ns["points"] = chunk; new_strokes.append(ns)
                    chunk = []
                else:
                    chunk.append((int(x), int(y)))
            if len(chunk) >= 2:
                ns = dict(meta); ns["points"] = chunk; new_strokes.append(ns)
        st["air_draw_strokes"] = new_strokes

    def _update_air_draw(self, st, hands, frame_shape):
        h, w = frame_shape[:2]
        pinching = False
        erasing = False
        pt = None
        mode = str(st.get("air_draw_mode", "draw"))
        if hands:
            lm = hands[0]
            def xy(i):
                p = lm[i]; return float(p.x), float(p.y)
            tx, ty = xy(4)
            ix, iy = xy(8)
            mx = (tx + ix) / 2.0
            my = (ty + iy) / 2.0
            pt = (int(np.clip(mx * w, 0, w - 1)), int(np.clip(my * h, 0, h - 1)))
            xs = [float(p.x) for p in lm]
            ys = [float(p.y) for p in lm]
            scale = max(max(xs) - min(xs), max(ys) - min(ys), 1e-6)
            pinch_dist = (((tx - ix) ** 2 + (ty - iy) ** 2) ** 0.5) / scale
            try:
                fist = (classify_gesture(lm) == "closed_fist")
            except Exception:
                fist = False
            pinch = pinch_dist < 0.15
            if mode == "erase":
                erasing = bool(fist)
            elif mode == "auto":
                # fist takes priority; only treat as pinch when not a fist
                erasing = bool(fist)
                pinching = (not erasing) and bool(pinch)
            else:
                pinching = bool(pinch)

        was_pinch = bool(st.get("air_draw_pinching", False))
        cur = st.get("air_draw_current")
        if not isinstance(cur, dict):
            cur = None

        if was_pinch and not pinching:
            if isinstance(cur, dict) and len(cur.get("points") or []) >= 2:
                st.setdefault("air_draw_strokes", []).append(cur)
            cur = None
        if ((mode not in ("draw", "auto")) or erasing) and isinstance(cur, dict):
            if len(cur.get("points") or []) >= 2:
                st.setdefault("air_draw_strokes", []).append(cur)
            cur = None
        st["air_draw_mode"] = mode

        if mode in ("draw", "auto") and pinching and pt is not None:
            if not was_pinch or cur is None:
                cur = {"color": tuple(st.get("air_draw_color", (255, 255, 255))),
                       "thickness": max(1, int(st.get("air_draw_thickness", 4))),
                       "points": [pt]}
            else:
                pts = cur.get("points") or []
                if pts:
                    lx, ly = pts[-1]
                    if abs(pt[0] - lx) + abs(pt[1] - ly) >= 1:
                        pts.append(pt)
                else:
                    pts = [pt]
                cur["points"] = pts
            st["air_draw_current"] = cur
        elif mode in ("erase", "auto") and erasing and pt is not None:
            self._air_draw_erase_at(st, pt, max(1, int(st.get("air_draw_thickness", 4))))
            st["air_draw_current"] = None
        else:
            st["air_draw_current"] = cur

        st["air_draw_last"] = pt
        st["air_draw_pinching"] = bool(pinching and mode in ("draw", "auto"))
        st["air_draw_erasing"] = bool(erasing and mode in ("erase", "auto"))

    def _render_air_draw(self, frame, st):
        if not bool(st.get("air_draw_enabled", False)):
            return
        def _draw_stroke(stroke):
            if isinstance(stroke, dict):
                pts_list = stroke.get("points") or []
                color = tuple(stroke.get("color", (255, 255, 255)))
                thickness = max(1, int(stroke.get("thickness", 4)))
            else:
                pts_list = list(stroke or [])
                color = (255, 255, 255)
                thickness = 4
            bgr = (int(color[2]), int(color[1]), int(color[0]))
            if len(pts_list) >= 2:
                pts = np.array(pts_list, dtype=np.int32).reshape((-1, 1, 2))
                cv2.polylines(frame, [pts], False, bgr, thickness, cv2.LINE_AA)
            elif len(pts_list) == 1:
                cv2.circle(frame, tuple(pts_list[0]), max(1, thickness // 2), bgr, -1, cv2.LINE_AA)
        for stroke in (st.get("air_draw_strokes") or []):
            _draw_stroke(stroke)
        cur = st.get("air_draw_current")
        if cur:
            _draw_stroke(cur)
        pt = st.get("air_draw_last")
        if pt is not None:
            mode = str(st.get("air_draw_mode", "draw"))
            if mode == "erase":
                if st.get("air_draw_erasing"):
                    r = max(1, int(st.get("air_draw_thickness", 4)))
                    cv2.circle(frame, tuple(pt), r, (0, 0, 255), 2, cv2.LINE_AA)
                    cv2.circle(frame, tuple(pt), 3, (0, 0, 255), -1, cv2.LINE_AA)
                else:
                    # show a small red dot cursor in erase mode when not fist-ing
                    cv2.circle(frame, tuple(pt), 6, (0, 0, 255), 1, cv2.LINE_AA)
            elif mode == "auto":
                if st.get("air_draw_erasing"):
                    r = max(1, int(st.get("air_draw_thickness", 4)))
                    cv2.circle(frame, tuple(pt), r, (0, 0, 255), 2, cv2.LINE_AA)
                    cv2.circle(frame, tuple(pt), 3, (0, 0, 255), -1, cv2.LINE_AA)
                elif st.get("air_draw_pinching"):
                    cv2.circle(frame, tuple(pt), 10, (0, 0, 0), 1, cv2.LINE_AA)
                    cv2.circle(frame, tuple(pt), 4, (0, 255, 0), -1, cv2.LINE_AA)
                else:
                    cv2.circle(frame, tuple(pt), 10, (0, 0, 0), 1, cv2.LINE_AA)
                    cv2.circle(frame, tuple(pt), 3, (120, 120, 120), -1, cv2.LINE_AA)
            else:
                if st.get("air_draw_pinching"):
                    cv2.circle(frame, tuple(pt), 10, (0, 0, 0), 1, cv2.LINE_AA)
                    cv2.circle(frame, tuple(pt), 4, (0, 255, 0), -1, cv2.LINE_AA)
                else:
                    cv2.circle(frame, tuple(pt), 10, (0, 0, 0), 1, cv2.LINE_AA)

    def _process_frame(self, frame, t0):
        st = self.state
        cam = st.get("vcam")
        person_mask = None
        detected_gesture = None
        hands = []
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

        # Gestures master toggle
        if not bool(st.get("gestures_enabled", True)):
            st["last_detected_gesture"] = None
            detected_gesture = None
        st["gesture_status"] = ("Hand: gestures disabled"
                                 if not bool(st.get("gestures_enabled", True))
                                 else (f"Hand: {st['last_detected_gesture']}"
                                       if st["last_detected_gesture"] else "Hand: not detected"))

        # Air draw (pinch thumb+index) / erase (closed fist) - separate from gesture effects
        if st["models_ready"] and bool(st.get("air_draw_enabled", False)):
            try:
                hands_list = hands if "hands" in locals() else []
                self._update_air_draw(st, hands_list, frame.shape)
                if not st.get("_air_draw_ok_logged"):
                    st["_air_draw_ok_logged"] = True
                    self._log("Air draw active (pinch thumb+index to draw, closed fist to erase)")
            except Exception as e:
                if not st.get("_air_draw_err_logged"):
                    st["_air_draw_err_logged"] = True
                    self._log(f"Air draw error: {e}")
        else:
            cur = st.get("air_draw_current")
            if isinstance(cur, dict) and len(cur.get("points") or []) >= 2:
                st.setdefault("air_draw_strokes", []).append(cur)
            st["air_draw_current"] = None
            st["air_draw_pinching"] = False
            st["air_draw_erasing"] = False
            st["air_draw_last"] = None

        # Live Add PNG anchor indicator: run this cheap probe every frame.
        try:
            _tx_probe = st["loader"].instances.get("add_png") or st["loader"].instances.get("transform_png")
            if _tx_probe is not None and hasattr(_tx_probe, "_probe_anchor"):
                _tx_probe._probe_anchor(person_mask, frame.shape)
                st["transform_status"] = getattr(_tx_probe, "anchor_status", "") or ""
        except Exception:
            pass

        # --- gesture debounce / toggle logic ---
        gestures_enabled = bool(st.get("gestures_enabled", True))
        for gesture in gesture_list:
            s = gesture_state[gesture]
            detected = (detected_gesture == gesture) and gestures_enabled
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
            if name == "disappear":
                return 1  # replaces you with the background, beneath overlays
            if name in ("face_overlay", "full_overlay", "transform_png", "add_png"):
                return 2
            if name == "text_overlay":
                return 3  # drawn last, on top of everything
            return 1

        loader = st["loader"]
        # Map legacy "transform_png" binding/forced key onto the renamed "add_png" plugin.
        if "transform_png" in candidate_effects and "add_png" in loader.instances:
            candidate_effects.discard("transform_png")
            candidate_effects.add("add_png")
        for effect_name in sorted(candidate_effects, key=_effect_priority):
            if effect_name == "(None)" or effect_name not in loader.instances:
                continue
            if effect_name in applied_effects:
                continue
            applied_effects.add(effect_name)

            active = bool(st["forced_effects"].get(effect_name, False))
            if effect_name == "add_png":
                active = active or bool(st["forced_effects"].get("transform_png", False))
            for gesture in gesture_list:
                binding = bindings.get(gesture, {})
                bound_name = binding.get("effect", "(None)")
                if effect_name == "add_png" and bound_name == "transform_png":
                    bound_name = "add_png"
                if bound_name == effect_name:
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
        if bool(st.get("air_draw_enabled", False)):
            mode = str(st.get("air_draw_mode", "draw"))
            lines.append(f"AirDraw: {mode} ({'pinch' if st.get('air_draw_pinching') else ('erase' if st.get('air_draw_erasing') else 'idle')})")
        self._draw_top_left_overlay(preview_frame, lines)

        # Air draw overlay (preview + virtual camera output)
        try:
            self._render_air_draw(out, st)
            self._render_air_draw(preview_frame, st)
        except Exception:
            pass

        # Trash badges at the top-left corner of each visible PNG (preview only).
        add_eff = loader.instances.get("add_png") or loader.instances.get("transform_png")
        st["trash_badges"] = self._draw_add_png_trash_badges(preview_frame, add_eff)
        # Resize box + corner handles for the selected Add PNG (preview only).
        if add_eff is not None and (
                st["forced_effects"].get("add_png", False)
                or st["forced_effects"].get("transform_png", False)):
            st["png_handles"] = self._draw_add_png_selection(
                preview_frame, add_eff, st.get("selected_add_png_id"))
        else:
            st["png_handles"] = []
        # Resize box + corner handles for the active Text Overlay (preview only).
        txt_eff = loader.instances.get("text_overlay")
        if txt_eff is not None and bool(st["forced_effects"].get("text_overlay", False)):
            st["text_bbox"], st["text_handles"] = self._draw_text_overlay_handles(
                preview_frame, txt_eff)
        else:
            st["text_bbox"] = None
            st["text_handles"] = []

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

        # clean output for virtual camera / OBS browser viewer (no UI handles/badges)
        out_clean = out.copy()

        # --- greenscreen selector preview (UI only) ---
        if st.get("selector_mode") == "greenscreen":
            preview_frame = _chromakey(
                preview_frame, st.get("chroma_key_rgb", (0, 255, 0)),
                st.get("chroma_similarity", 0.35))

        with st["frame_lock"]:
            st["latest_preview"] = preview_frame
            st["latest_output"] = out_clean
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
    def _draw_add_png_trash_badges(frame, add_eff):
        """Draw a small trash icon at the top-left of every visible Add PNG.

        Returns a list of (x0, y0, x1, y1, item_id) rects in frame coords for
        click hit-testing on the preview label (UI-only; never sent to vcam).
        """
        if add_eff is None or not hasattr(add_eff, "snapshot"):
            return []
        h, w = frame.shape[:2]
        badge = max(18, min(36, int(w * 0.04)))
        badges = []
        for item in add_eff.snapshot():
            if float(item.get("alpha", 0.0)) <= 0.05:
                continue
            p = item.get("placement")
            if not p:
                continue
            tx, ty, tw, th = p
            x0 = max(0, int(round(tx)))
            y0 = max(0, int(round(ty)))
            x1 = min(w, x0 + badge)
            y1 = min(h, y0 + badge)
            if x1 <= x0 or y1 <= y0:
                continue
            # Dark badge with light border
            cv2.rectangle(frame, (x0, y0), (x1 - 1, y1 - 1), (20, 20, 20), -1)
            cv2.rectangle(frame, (x0, y0), (x1 - 1, y1 - 1), (230, 230, 230), 1)
            # Simple trash-can glyph: lid, handle, body, two ribs
            bx0, by0 = x0 + max(3, badge // 5), y0 + max(4, badge // 5)
            bx1, by1 = x1 - 1 - max(3, badge // 5), y1 - 1 - max(3, badge // 5)
            if bx1 > bx0 + 4 and by1 > by0 + 6:
                lid_y = by0 + max(2, (by1 - by0) // 5)
                cv2.line(frame, (bx0, lid_y), (bx1, lid_y), (240, 240, 240), 1, cv2.LINE_AA)
                mx = (bx0 + bx1) // 2
                cv2.line(frame, (mx - 1, by0), (mx - 1, lid_y), (240, 240, 240), 1, cv2.LINE_AA)
                cv2.line(frame, (mx + 1, by0), (mx + 1, lid_y), (240, 240, 240), 1, cv2.LINE_AA)
                body_x0, body_x1 = bx0 + 1, bx1 - 1
                body_y0, body_y1 = lid_y + 1, by1
                cv2.rectangle(frame, (body_x0, body_y0), (body_x1, body_y1), (240, 240, 240), 1)
                for frac in (0.35, 0.65):
                    rx = int(round(body_x0 + (body_x1 - body_x0) * frac))
                    cv2.line(frame, (rx, body_y0 + 2), (rx, body_y1 - 2), (240, 240, 240), 1, cv2.LINE_AA)
            badges.append((x0, y0, x1, y1, item.get("id")))
        return badges

    @staticmethod
    def _draw_add_png_selection(frame, add_eff, selected_id=None):
        """Draw a border + 4 corner resize handles around the selected Add PNG.

        Returns ``[(x0, y0, x1, y1, corner, item_id)]`` hit rects in frame
        coords for click hit-testing on the preview label. Preview-only; never
        sent to the virtual camera.
        """
        if add_eff is None or not hasattr(add_eff, "snapshot"):
            return []
        item = None
        for it in add_eff.snapshot():
            if it.get("id") == selected_id:
                item = it
                break
        if item is None or float(item.get("alpha", 0.0)) <= 0.05:
            return []
        p = item.get("placement")
        if not p:
            return []
        h, w = frame.shape[:2]
        tx, ty, tw, th = p
        x0, y0 = max(0, int(round(tx))), max(0, int(round(ty)))
        x1, y1 = min(w, int(round(tx + tw))), min(h, int(round(ty + th)))
        if x1 <= x0 or y1 <= y0:
            return []
        color = (255, 215, 135)  # BGR: warm cyan/gold accent
        cv2.rectangle(frame, (x0, y0), (x1 - 1, y1 - 1), color, 1)
        r = max(5, min(10, int(w * 0.012)))
        # Skip any corner covered by a PNG's trash badge (trash wins there).
        badge = max(18, min(36, int(w * 0.04)))
        badges = []
        for it in add_eff.snapshot():
            if float(it.get("alpha", 0.0)) <= 0.05:
                continue
            p2 = it.get("placement")
            if not p2:
                continue
            bx0, by0 = max(0, int(round(p2[0]))), max(0, int(round(p2[1])))
            badges.append((bx0, by0, min(w, bx0 + badge), min(h, by0 + badge)))
        handles = []
        item_id = item.get("id")
        for name, hx, hy in (("tl", x0, y0), ("tr", x1 - 1, y0),
                             ("bl", x0, y1 - 1), ("br", x1 - 1, y1 - 1)):
            if any(bx0 <= hx <= bx1 and by0 <= hy <= by1
                   for bx0, by0, bx1, by1 in badges):
                continue
            cv2.rectangle(frame, (hx - r, hy - r), (hx + r, hy + r), (20, 20, 20), -1)
            cv2.rectangle(frame, (hx - r, hy - r), (hx + r, hy + r), color, 1)
            cv2.line(frame, (hx - 2, hy - 2), (hx + 2, hy + 2), color, 1, cv2.LINE_AA)
            handles.append((hx - r - 4, hy - r - 4, hx + r + 4, hy + r + 4, name, item_id))
        return handles

    @staticmethod
    def _draw_text_overlay_handles(frame, txt_eff):
        """Draw a selection box + 4 corner resize handles around overlay text.

        Returns ``(bbox, handles)`` where ``bbox`` is ``(x0,y0,x1,y1)`` in frame
        coords (clipped) and ``handles`` is a list of
        ``(x0, y0, x1, y1, corner_name)`` hit rects for the preview label.
        Preview-only; never sent to the virtual camera.
        """
        bbox = getattr(txt_eff, "text_bbox", None)
        if not bbox:
            return None, []
        h, w = frame.shape[:2]
        x0, y0 = max(0, int(round(bbox[0]))), max(0, int(round(bbox[1])))
        x1, y1 = min(w, int(round(bbox[2]))), min(h, int(round(bbox[3])))
        if x1 <= x0 or y1 <= y0:
            return None, []
        cv2.rectangle(frame, (x0, y0), (x1 - 1, y1 - 1), (210, 210, 255), 1)
        r = max(5, min(10, int(w * 0.012)))
        handles = []
        for name, hx, hy in (("tl", x0, y0), ("tr", x1 - 1, y0),
                             ("bl", x0, y1 - 1), ("br", x1 - 1, y1 - 1)):
            cv2.rectangle(frame, (hx - r, hy - r), (hx + r, hy + r), (20, 20, 20), -1)
            cv2.rectangle(frame, (hx - r, hy - r), (hx + r, hy + r), (255, 255, 255), 1)
            cv2.line(frame, (hx - 2, hy - 2), (hx + 2, hy + 2), (255, 255, 255), 1, cv2.LINE_AA)
            handles.append((hx - r - 4, hy - r - 4, hx + r + 4, hy + r + 4, name))
        return (x0, y0, x1, y1), handles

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
        "transform_png": "Add PNG",
        "add_png": "Add PNG",
        "text_overlay": "Text Overlay",
        "disappear": "Disappear",
        "ascii": "ASCII",
    }

    def __init__(self):
        super().__init__()
        self.setWindowTitle("Ayecam - Webcam Effects Studio (dont ask why its called ayecam)")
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

        self._build_ui()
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


    # ---- OG UI builders copied from the original app_qt.py ----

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
        self.preview_label = QLabel("Preview")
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
        self.stop_btn.clicked.connect(self._stop)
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
        names = ("goku_teleport", "face_pixelate", "glitch", "ascii", "text_overlay")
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
        for i, name in enumerate(("goku_teleport", "face_pixelate", "glitch", "text_overlay")):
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
        if pt is None:
            return
        r2 = float(radius) * float(radius)
        new_strokes = []
        for stroke in (st.get("air_draw_strokes") or []):
            if isinstance(stroke, dict):
                pts = list(stroke.get("points") or [])
                meta = {k: v for k, v in stroke.items() if k != "points"}
            else:
                pts = list(stroke or [])
                meta = {"color": (255, 255, 255), "thickness": 4}
            if not pts:
                continue
            chunk = []
            for x, y in pts:
                dx = float(x - pt[0]); dy = float(y - pt[1])
                if (dx * dx + dy * dy) <= r2:
                    if len(chunk) >= 2:
                        ns = dict(meta); ns["points"] = chunk; new_strokes.append(ns)
                    chunk = []
                else:
                    chunk.append((int(x), int(y)))
            if len(chunk) >= 2:
                ns = dict(meta); ns["points"] = chunk; new_strokes.append(ns)
        st["air_draw_strokes"] = new_strokes

    def _update_air_draw(self, st, hands, frame_shape):
        h, w = frame_shape[:2]
        pinching = False
        erasing = False
        pt = None
        mode = str(st.get("air_draw_mode", "draw"))
        if hands:
            lm = hands[0]
            def xy(i):
                p = lm[i]; return float(p.x), float(p.y)
            tx, ty = xy(4)
            ix, iy = xy(8)
            mx = (tx + ix) / 2.0
            my = (ty + iy) / 2.0
            pt = (int(np.clip(mx * w, 0, w - 1)), int(np.clip(my * h, 0, h - 1)))
            xs = [float(p.x) for p in lm]
            ys = [float(p.y) for p in lm]
            scale = max(max(xs) - min(xs), max(ys) - min(ys), 1e-6)
            pinch_dist = (((tx - ix) ** 2 + (ty - iy) ** 2) ** 0.5) / scale
            try:
                fist = (classify_gesture(lm) == "closed_fist")
            except Exception:
                fist = False
            pinch = pinch_dist < 0.15
            if mode == "erase":
                erasing = bool(fist)
            elif mode == "auto":
                # fist takes priority; only treat as pinch when not a fist
                erasing = bool(fist)
                pinching = (not erasing) and bool(pinch)
            else:
                pinching = bool(pinch)

        was_pinch = bool(st.get("air_draw_pinching", False))
        cur = st.get("air_draw_current")
        if not isinstance(cur, dict):
            cur = None

        if was_pinch and not pinching:
            if isinstance(cur, dict) and len(cur.get("points") or []) >= 2:
                st.setdefault("air_draw_strokes", []).append(cur)
            cur = None
        if ((mode not in ("draw", "auto")) or erasing) and isinstance(cur, dict):
            if len(cur.get("points") or []) >= 2:
                st.setdefault("air_draw_strokes", []).append(cur)
            cur = None
        st["air_draw_mode"] = mode

        if mode in ("draw", "auto") and pinching and pt is not None:
            if not was_pinch or cur is None:
                cur = {"color": tuple(st.get("air_draw_color", (255, 255, 255))),
                       "thickness": max(1, int(st.get("air_draw_thickness", 4))),
                       "points": [pt]}
            else:
                pts = cur.get("points") or []
                if pts:
                    lx, ly = pts[-1]
                    if abs(pt[0] - lx) + abs(pt[1] - ly) >= 1:
                        pts.append(pt)
                else:
                    pts = [pt]
                cur["points"] = pts
            st["air_draw_current"] = cur
        elif mode in ("erase", "auto") and erasing and pt is not None:
            self._air_draw_erase_at(st, pt, max(1, int(st.get("air_draw_thickness", 4))))
            st["air_draw_current"] = None
        else:
            st["air_draw_current"] = cur

        st["air_draw_last"] = pt
        st["air_draw_pinching"] = bool(pinching and mode in ("draw", "auto"))
        st["air_draw_erasing"] = bool(erasing and mode in ("erase", "auto"))

    def _render_air_draw(self, frame, st):
        if not bool(st.get("air_draw_enabled", False)):
            return
        def _draw_stroke(stroke):
            if isinstance(stroke, dict):
                pts_list = stroke.get("points") or []
                color = tuple(stroke.get("color", (255, 255, 255)))
                thickness = max(1, int(stroke.get("thickness", 4)))
            else:
                pts_list = list(stroke or [])
                color = (255, 255, 255)
                thickness = 4
            bgr = (int(color[2]), int(color[1]), int(color[0]))
            if len(pts_list) >= 2:
                pts = np.array(pts_list, dtype=np.int32).reshape((-1, 1, 2))
                cv2.polylines(frame, [pts], False, bgr, thickness, cv2.LINE_AA)
            elif len(pts_list) == 1:
                cv2.circle(frame, tuple(pts_list[0]), max(1, thickness // 2), bgr, -1, cv2.LINE_AA)
        for stroke in (st.get("air_draw_strokes") or []):
            _draw_stroke(stroke)
        cur = st.get("air_draw_current")
        if cur:
            _draw_stroke(cur)
        pt = st.get("air_draw_last")
        if pt is not None:
            mode = str(st.get("air_draw_mode", "draw"))
            if mode == "erase":
                if st.get("air_draw_erasing"):
                    r = max(1, int(st.get("air_draw_thickness", 4)))
                    cv2.circle(frame, tuple(pt), r, (0, 0, 255), 2, cv2.LINE_AA)
                    cv2.circle(frame, tuple(pt), 3, (0, 0, 255), -1, cv2.LINE_AA)
                else:
                    # show a small red dot cursor in erase mode when not fist-ing
                    cv2.circle(frame, tuple(pt), 6, (0, 0, 255), 1, cv2.LINE_AA)
            elif mode == "auto":
                if st.get("air_draw_erasing"):
                    r = max(1, int(st.get("air_draw_thickness", 4)))
                    cv2.circle(frame, tuple(pt), r, (0, 0, 255), 2, cv2.LINE_AA)
                    cv2.circle(frame, tuple(pt), 3, (0, 0, 255), -1, cv2.LINE_AA)
                elif st.get("air_draw_pinching"):
                    cv2.circle(frame, tuple(pt), 10, (0, 0, 0), 1, cv2.LINE_AA)
                    cv2.circle(frame, tuple(pt), 4, (0, 255, 0), -1, cv2.LINE_AA)
                else:
                    cv2.circle(frame, tuple(pt), 10, (0, 0, 0), 1, cv2.LINE_AA)
                    cv2.circle(frame, tuple(pt), 3, (120, 120, 120), -1, cv2.LINE_AA)
            else:
                if st.get("air_draw_pinching"):
                    cv2.circle(frame, tuple(pt), 10, (0, 0, 0), 1, cv2.LINE_AA)
                    cv2.circle(frame, tuple(pt), 4, (0, 255, 0), -1, cv2.LINE_AA)
                else:
                    cv2.circle(frame, tuple(pt), 10, (0, 0, 0), 1, cv2.LINE_AA)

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
        for attr, enabled in (("start_btn", True), ("stop_btn", False),
                              ("cam_combo", True), ("refresh_cam_btn", True)):
            widget = getattr(self, attr, None)
            if _widget_alive(widget):
                widget.setEnabled(enabled)
        self._sync_run_switch()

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
        from api_server import start_http_api_server
        start_http_api_server(self)


def main():
    app = QApplication(sys.argv)
    app.setStyleSheet(MONOCHROME_QSS)
    win = AyecamQt()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
