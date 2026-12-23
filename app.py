#!/usr/bin/env python3
"""
Ayecam — Webcam Effects Studio

Features:
- Live camera preview (tkinter)
- MediaPipe HandLandmarker + ImageSegmenter (VIDEO mode)
- Background capture/recapture with countdown
- Gesture detection → effect binding (JSON, editable in UI)
- Hot-importable effect plugins in effects/
- Virtual camera output via v4l2loopback (pyvirtualcam)
- Face pixelation censorship always applied
"""
from __future__ import annotations

import os
import sys
import math
import time
import json
import threading
import importlib
from pathlib import Path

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
from typing import Callable, Dict, List, Optional, Tuple

# Optional GUI deps (only needed for the legacy Tkinter app; app_qt.py imports
# constants/helpers from this module).
try:
    from PIL import Image, ImageTk
except Exception:
    Image = ImageTk = None

try:
    import tkinter as tk
    from tkinter import ttk, filedialog, messagebox
    _TK_AVAILABLE = True
except Exception:
    tk = ttk = filedialog = messagebox = None
    _TK_AVAILABLE = False

try:
    from tkinterdnd2 import DND_FILES, TkinterDnD
except Exception:
    DND_FILES = TkinterDnD = None

# --------------------------------------------------------------------------- constants / paths

# When packaged (PyInstaller), bundled assets live in _MEIPASS but settings
# should be stored next to the executable / current working dir so they're writable.
def _app_base_dir() -> str:
    if getattr(sys, "frozen", False):
        return str(Path(getattr(sys, "_MEIPASS", Path(sys.executable).resolve().parent)))
    return str(Path(__file__).resolve().parent)

def _writable_dir() -> str:
    if getattr(sys, "frozen", False):
        # Keep settings alongside the exe so the portable folder is self-contained.
        return str(Path(sys.executable).resolve().parent)
    return str(Path(__file__).resolve().parent)

HERE = _app_base_dir()
WRITABLE_DIR = _writable_dir()
EFFECTS_DIR = os.path.join(HERE, "effects")
if EFFECTS_DIR not in sys.path:
    sys.path.insert(0, EFFECTS_DIR)

GESTURES_FILE = os.path.join(WRITABLE_DIR, "gestures.json")

MODEL_HAND = os.path.join(HERE, "hand_landmarker.task")
MODEL_SEG = os.path.join(HERE, "selfie_segmenter.tflite")
MODEL_FACE = os.path.join(HERE, "face_detector.tflite")

BUILT_IN_GESTURES = [
    "two_finger_seal", "open_palm", "closed_fist", "pointing_index",
    "two_hands_chest", "joined_palms", "fingers_forehead",
]

TRIGGER_MODES = ["hold", "toggle"]

GESTURE_HOLD_SECONDS = 0.4
GESTURE_RELEASE_SECONDS = 0.3
BG_COUNTDOWN_SECONDS = 10
BG_CAPTURE_FRAMES = 30

# --------------------------------------------------------------------------- gesture detection helpers


def _joint_angle_degrees(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """Angle at joint ``b`` between points ``a``-``b``-``c``, in degrees."""
    v1 = a - b
    v2 = c - b
    denom = np.linalg.norm(v1) * np.linalg.norm(v2)
    if denom < 1e-6:
        return 0.0
    cosine = float(np.clip(np.dot(v1, v2) / denom, -1.0, 1.0))
    return float(np.degrees(np.arccos(cosine)))


def _finger_extended(points: np.ndarray, base: int) -> bool:
    """True when the finger starting at landmark ``base`` is held straight.

    A straight finger has both of its joints near 180 degrees; bent fingers
    curl well below that.
    """
    return (
        _joint_angle_degrees(points[base], points[base + 1], points[base + 2]) > 150.0
        and _joint_angle_degrees(points[base + 1], points[base + 2], points[base + 3]) > 150.0
    )


def fingers_on_forehead(hands, faces, width: int, height: int) -> bool:
    """Joined extended index/middle fingertips over a detected forehead (Goku)."""
    if not faces or not hands:
        return False
    for hand in hands:
        if len(hand) != 21:
            continue
        points = np.asarray([(p.x * width, p.y * height) for p in hand], np.float32)
        if not np.isfinite(points).all():
            continue
        hand_size = max(
            np.linalg.norm(points[5] - points[17]),
            np.linalg.norm(points[0] - points[9]),
        )
        if hand_size < 10:
            continue
        # Index and middle extended; ring, pinky and thumb folded away.
        if not (_finger_extended(points, 5) and _finger_extended(points, 9)):
            continue
        if _finger_extended(points, 13) or _finger_extended(points, 17):
            continue
        if _joint_angle_degrees(points[2], points[3], points[4]) > 140.0:
            continue
        # Fingertips close together and pointing the same way.
        if np.linalg.norm(points[8] - points[12]) > hand_size * 0.55:
            continue
        index_dir = points[8] - points[5]
        middle_dir = points[12] - points[9]
        alignment = np.dot(index_dir, middle_dir) / max(
            np.linalg.norm(index_dir) * np.linalg.norm(middle_dir), 1e-6,
        )
        if alignment < 0.7:
            continue
        for x, y, face_width, face_height in faces:
            if face_width < 30 or face_height < 30:
                continue
            # Generous band across the upper face, allowing for hairline
            # and temple placement plus camera mirroring.
            band_x0 = x - 0.22 * face_width
            band_x1 = x + 1.22 * face_width
            band_y0 = y - 0.20 * face_height
            band_y1 = y + 0.48 * face_height
            tips = points[[8, 12]]
            if (np.all((tips[:, 0] >= band_x0) & (tips[:, 0] <= band_x1))
                    and np.all((tips[:, 1] >= band_y0) & (tips[:, 1] <= band_y1))):
                return True
    return False


def classify_gesture(hand) -> str:
    """Single-hand gesture classification used by the original script."""
    if len(hand) != 21:
        return "none"
    pts = np.asarray([(p.x, p.y, p.z) for p in hand], np.float32)
    finger_tips = [4, 8, 12, 16, 20]
    finger_pips = [3, 6, 10, 14, 18]
    extended = [
        pts[tip][1] < pts[pip][1] for tip, pip in zip(finger_tips, finger_pips)
    ]
    if extended[1] and extended[2] and not extended[0] and not extended[3] and not extended[4]:
        return "two_finger_seal"
    if all(extended):
        return "open_palm"
    if not any(extended[1:]):
        return "closed_fist"
    if extended[1] and not extended[2] and not extended[3] and not extended[4]:
        return "pointing_index"
    return "none"


def hands_touch_at_chest(hands, width: int, height: int, person_mask: np.ndarray) -> bool:
    """Both hands touching near centre of person bbox (chest)."""
    if len(hands) < 2:
        return False
    if person_mask is None or person_mask.sum() == 0:
        return False
    ys, xs = np.where(person_mask > 128)
    if len(xs) == 0:
        return False
    cx = (xs.min() + xs.max()) / 2
    cy = (ys.min() + ys.max()) / 2
    pts0 = np.asarray([(p.x * width, p.y * height) for p in hands[0]], np.float32)
    pts1 = np.asarray([(p.x * width, p.y * height) for p in hands[1]], np.float32)
    palm0 = (pts0[0] + pts0[5] + pts0[9] + pts0[13] + pts0[17]) / 5
    palm1 = (pts1[0] + pts1[5] + pts1[9] + pts1[13] + pts1[17]) / 5
    if np.linalg.norm(palm0 - palm1) > 60:
        return False
    if (np.linalg.norm(palm0 - np.array([cx, cy])) > 120 or
            np.linalg.norm(palm1 - np.array([cx, cy])) > 120):
        return False
    return True


def joined_palms(hands, width: int, height: int) -> bool:
    if len(hands) < 2:
        return False
    pts0 = np.asarray([(p.x * width, p.y * height) for p in hands[0]], np.float32)
    pts1 = np.asarray([(p.x * width, p.y * height) for p in hands[1]], np.float32)
    palm0 = (pts0[0] + pts0[5] + pts0[9] + pts0[13] + pts0[17]) / 5
    palm1 = (pts1[0] + pts1[5] + pts1[9] + pts1[13] + pts1[17]) / 5
    return np.linalg.norm(palm0 - palm1) < 40


# --------------------------------------------------------------------------- face pixelation


def _pixelate_face_roi(frame: np.ndarray, x: int, y: int, w: int, h: int,
                       cell_size: int = 16) -> np.ndarray:
    """Pixelate a face ROI in-place with blocky mosaic censorship pixels.

    frame is modified in-place and also returned.
    """
    if w <= 0 or h <= 0:
        return frame
    H, W = frame.shape[:2]
    # Clamp to frame bounds
    x0 = max(0, int(x))
    y0 = max(0, int(y))
    x1 = min(W, int(x + w))
    y1 = min(H, int(y + h))
    if x1 <= x0 or y1 <= y0:
        return frame
    roi = frame[y0:y1, x0:x1]
    small_h = max(1, roi.shape[0] // cell_size)
    small_w = max(1, roi.shape[1] // cell_size)
    small = cv2.resize(roi, (small_w, small_h), interpolation=cv2.INTER_AREA)
    pixelated = cv2.resize(small, (roi.shape[1], roi.shape[0]), interpolation=cv2.INTER_NEAREST)
    frame[y0:y1, x0:x1] = pixelated
    return frame


# --------------------------------------------------------------------------- bindings I/O


def load_bindings(path: str = GESTURES_FILE) -> dict:
    if not os.path.exists(path):
        return {
            "version": 1,
            "bindings": {g: {"effect": "(None)", "mode": "hold"} for g in BUILT_IN_GESTURES},
            "gestures": list(BUILT_IN_GESTURES),
            "trigger_modes": list(TRIGGER_MODES),
        }
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if data.get("version") != 1:
        data["version"] = 1
    return data


def save_bindings(data: dict, path: str = GESTURES_FILE):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


# --------------------------------------------------------------------------- effect loader


class EffectLoader:
    """Loads effect modules from ``effects/`` and instantiates their plugins."""

    def __init__(self, effects_dir: str = EFFECTS_DIR):
        self.effects_dir = effects_dir
        self.classes: Dict[str, type] = {}      # effect name -> class
        self.instances: Dict[str, object] = {}  # effect name -> instance
        if self.effects_dir not in sys.path:
            sys.path.insert(0, effects_dir)

    def reload(self) -> List[str]:
        """Discover and instantiate every Effect subclass in effects/.

        Returns the sorted list of loaded effect names.
        """
        from effect_base import Effect

        self.classes.clear()
        self.instances.clear()
        if not os.path.isdir(self.effects_dir):
            return []
        for fname in sorted(os.listdir(self.effects_dir)):
            if not fname.endswith(".py") or fname in ("__init__.py", "effect_base.py"):
                continue
            stem = fname[:-3]
            try:
                # Force a fresh module object so edits to the file are picked up.
                if stem in sys.modules:
                    del sys.modules[stem]
                mod = importlib.import_module(stem)
            except Exception as exc:  # pragma: no cover - report to UI
                print(f"[Ayecam] failed to load {fname}: {exc}", file=sys.stderr)
                continue
            for attr in dir(mod):
                cls = getattr(mod, attr)
                if (
                    isinstance(cls, type)
                    and issubclass(cls, Effect)
                    and cls is not Effect
                    and getattr(cls, "name", None)
                ):
                    self.classes[cls.name] = cls
                    try:
                        self.instances[cls.name] = cls()
                    except Exception as exc:  # pragma: no cover
                        print(f"[Ayecam] failed to instantiate {cls.name}: {exc}",
                              file=sys.stderr)
        return sorted(self.classes.keys())


# --------------------------------------------------------------------------- main app


class AyecamApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Ayecam — Webcam Effects Studio")
        self.root.geometry("1280x800")
        self.root.minsize(1000, 700)

        # Camera / output settings
        self.camera_device = "/dev/video0"   # input webcam
        self.vcam_device = "/dev/video10"     # v4l2loopback output
        self.width = 640
        self.height = 480
        self.fps = 30

        # MediaPipe
        self.models_ready = False
        self.hand_landmarker = None
        self.segmenter = None
        self.face_detector = None
        self.stop_event = None

        # Effects
        self.loader = EffectLoader()
        self.effect_names: List[str] = []
        self.bindings_data = load_bindings()
        self.bindings = self.bindings_data.get("bindings", {})
        self.gesture_list = self.bindings_data.get("gestures", BUILT_IN_GESTURES)

        # Gesture state
        self.gesture_state = {
            g: {"pressed": False, "just_pressed": False, "press_start": None, "release_start": None}
            for g in self.gesture_list
        }
        self.gesture_gates = {g: _Gate() for g in ("two_hands_chest", "joined_palms", "fingers_forehead")}
        self.effect_toggles: Dict[str, bool] = {g: False for g in self.gesture_list}

        # Force-activated effects (independent of gesture bindings)
        # Maps effect_name -> True when force-toggled on.
        self.forced_effects: Dict[str, bool] = {}
        # Maps effect_name -> its bound gesture (if any) so gesture state
        # can be merged for bindings that still exist.
        self.effect_to_gesture: Dict[str, str] = {}

        # Background capture
        self.background: Optional[np.ndarray] = None
        self.bg_state = "idle"
        self.bg_phase_start = 0.0
        self.bg_frames: List[np.ndarray] = []

        # Frame handling
        self.latest_preview = None
        self.frame_lock = None
        self.last_frame_time = time.monotonic()
        self.last_detected_gesture = None
        self.last_detected_time = 0.0

        # UI
        self.preview_canvas = None
        self.canvas_image = None
        self.status_text = None
        self.bg_status_var = None
        self.gesture_status_var = None
        self.effects_var = None

        self._build_gui()
        self._refresh_effects_list()

        # Start UI preview poll
        self.root.after(33, self._poll_preview)

    # ---------------------------------------------------------------------- GUI

    def _build_gui(self):
        # Layout: left = preview, right = controls
        left = ttk.Frame(self.root, padding=6)
        left.grid(row=0, column=0, sticky="nsew")
        right = ttk.Frame(self.root, padding=6)
        right.grid(row=0, column=1, sticky="nsew")
        self.root.columnconfigure(0, weight=3)
        self.root.columnconfigure(1, weight=1)
        self.root.rowconfigure(0, weight=1)
        left.rowconfigure(0, weight=1)
        left.columnconfigure(0, weight=1)

        # Preview canvas
        self.preview_canvas = tk.Canvas(left, bg="#111111", highlightthickness=0)
        self.preview_canvas.grid(row=0, column=0, sticky="nsew")

        # Camera controls
        cam = ttk.LabelFrame(right, text="Camera / Output", padding=6)
        cam.grid(row=0, column=0, sticky="ew", pady=(0, 6))
        cam.columnconfigure(1, weight=1)

        ttk.Label(cam, text="webcam (in):").grid(row=0, column=0, sticky="w")
        self.device_var = tk.StringVar(value=self.camera_device)
        self.device_entry = ttk.Entry(cam, textvariable=self.device_var)
        self.device_entry.grid(row=0, column=1, sticky="ew", padx=(4, 0))

        btns = ttk.Frame(cam)
        btns.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(6, 0))
        btns.columnconfigure(0, weight=1)
        btns.columnconfigure(1, weight=1)
        self.start_btn = ttk.Button(btns, text="Start", command=self._start)
        self.start_btn.grid(row=0, column=0, sticky="ew", padx=(0, 2))
        self.stop_btn = ttk.Button(btns, text="Stop", command=self._stop, state="disabled")
        self.stop_btn.grid(row=0, column=1, sticky="ew", padx=(2, 0))

        self.gesture_status_var = tk.StringVar(value="Hand: not detected")
        ttk.Label(cam, textvariable=self.gesture_status_var, foreground="#666666").grid(
            row=2, column=0, columnspan=2, sticky="w", pady=(4, 0))

        # Test / force effect buttons (for debugging without perfect gestures)
        testf = ttk.Frame(cam)
        testf.grid(row=3, column=0, columnspan=2, sticky="ew", pady=(6, 0))
        testf.columnconfigure(0, weight=1)
        testf.columnconfigure(1, weight=1)
        # Single toggle buttons (On/Off in one button each)
        self.goku_toggle_btn = ttk.Button(testf, text="Goku: OFF", command=lambda: self._toggle_effect("goku_teleport"))
        self.goku_toggle_btn.grid(row=0, column=0, columnspan=2, sticky="ew", pady=(0, 2))
        self.face_toggle_btn = ttk.Button(testf, text="Face Pixelate: OFF", command=lambda: self._toggle_effect("face_pixelate"))
        self.face_toggle_btn.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(0, 2))
        ttk.Button(testf, text="Release All", command=self._release_all_effects).grid(
            row=2, column=0, columnspan=2, sticky="ew", pady=(4, 0))

        # Overlay effects (merged into one panel)
        overlay_frame = ttk.LabelFrame(right, text="Overlay Effects", padding=6)
        overlay_frame.grid(row=1, column=0, sticky="ew", pady=(0, 6))
        overlay_frame.columnconfigure(0, weight=1)
        self.overlay_toggle_btn = ttk.Button(overlay_frame, text="Face Overlay: OFF", command=lambda: self._toggle_effect("face_overlay"))
        self.overlay_toggle_btn.grid(row=0, column=0, sticky="ew", pady=(0, 2))
        self.full_overlay_toggle_btn = ttk.Button(overlay_frame, text="Full Overlay: OFF", command=lambda: self._toggle_effect("full_overlay"))
        self.full_overlay_toggle_btn.grid(row=1, column=0, sticky="ew", pady=(0, 2))
        ttk.Button(overlay_frame, text="Pick Overlay Image", command=self._pick_overlay_image).grid(
            row=2, column=0, sticky="ew", pady=(0, 2))
        # Fade seconds input
        fade_row = ttk.Frame(overlay_frame)
        fade_row.grid(row=3, column=0, sticky="ew", pady=(4, 0))
        ttk.Label(fade_row, text="Fade seconds:").pack(side="left")
        self.fade_var = tk.StringVar(value="1.0")
        fade_entry = ttk.Entry(fade_row, textvariable=self.fade_var, width=6)
        fade_entry.pack(side="left", padx=(4, 0))
        fade_entry.bind("<Return>", self._apply_fade)
        fade_entry.bind("<FocusOut>", self._apply_fade)

        # background
        bg = ttk.LabelFrame(right, text="Background", padding=6)
        bg.grid(row=2, column=0, sticky="ew", pady=(0, 6))
        bg = ttk.LabelFrame(right, text="Background", padding=6)
        bg.grid(row=2, column=0, sticky="ew", pady=(0, 6))
        bg.columnconfigure(0, weight=1)
        self.bg_btn = ttk.Button(bg, text="Recapture Background", command=self._request_bg_capture)
        self.bg_btn.grid(row=0, column=0, sticky="ew")
        self.bg_status_var = tk.StringVar(value="Background: not captured")
        ttk.Label(bg, textvariable=self.bg_status_var, foreground="#666666").grid(
            row=1, column=0, sticky="w", pady=(4, 0))

        # gesture bindings
        bind = ttk.LabelFrame(right, text="Gesture Bindings", padding=6)
        bind.grid(row=3, column=0, sticky="nsew", pady=(0, 6))
        bind.columnconfigure(0, weight=1)
        right.rowconfigure(3, weight=1)

        hdr = ttk.Frame(bind)
        hdr.grid(row=0, column=0, sticky="ew", pady=(0, 2))
        ttk.Label(hdr, text="Gesture", font=("Segoe UI", 9, "bold")).pack(side="left")
        ttk.Label(hdr, text="Mode", font=("Segoe UI", 9, "bold")).pack(side="left", padx=(40, 0))
        ttk.Label(hdr, text="Effect", font=("Segoe UI", 9, "bold")).pack(side="left", padx=(20, 0))

        self.bindings_canvas = tk.Canvas(bind, height=220, highlightthickness=0)
        self.bindings_rows_frame = ttk.Frame(self.bindings_canvas)
        self.bindings_canvas.create_window((0, 0), window=self.bindings_rows_frame,
                                           anchor="nw")
        self.bindings_canvas.grid(row=1, column=0, sticky="nsew")
        self.bindings_scroll = ttk.Scrollbar(bind, orient="vertical", command=self.bindings_canvas.yview)
        self.bindings_canvas.configure(yscrollcommand=self.bindings_scroll.set)
        self.bindings_scroll.grid(row=1, column=1, sticky="ns")
        self.bindings_rows_frame.bind("<Configure>",
                                      lambda e: self.bindings_canvas.configure(
                                          scrollregion=self.bindings_canvas.bbox("all")))

        bind_btns = ttk.Frame(bind)
        bind_btns.grid(row=2, column=0, sticky="ew", pady=(4, 0))
        ttk.Button(bind_btns, text="Save Bindings", command=self._save_bindings).pack(
            side="left", fill="x", expand=True, padx=(0, 4))
        ttk.Button(bind_btns, text="Reset to Defaults", command=self._reset_bindings).pack(
            side="left", fill="x", expand=True)

        # plugin importer
        plug = ttk.LabelFrame(right, text="Plugins / Scripts", padding=6)
        plug.grid(row=4, column=0, sticky="ew", pady=(0, 6))
        plug.columnconfigure(0, weight=1)
        ttk.Button(plug, text="Import Script (.py)", command=self._import_script).grid(
            row=0, column=0, sticky="ew")
        self.effects_var = tk.StringVar(value="Effects: 0 loaded")
        ttk.Label(plug, textvariable=self.effects_var, foreground="#666666").grid(
            row=1, column=0, sticky="w", pady=(4, 0))

        # status log
        logf = ttk.LabelFrame(right, text="Status", padding=6)
        logf.grid(row=6, column=0, sticky="nsew", pady=(0, 0))
        logf.columnconfigure(0, weight=1)
        right.rowconfigure(6, weight=1)
        self.status_text = tk.Text(logf, height=8, width=1, wrap="word",
                                   state="disabled", bg="#f7f7f7")
        self.status_text.grid(row=0, column=0, sticky="nsew")
        log_scroll = ttk.Scrollbar(logf, command=self.status_text.yview)
        log_scroll.grid(row=0, column=1, sticky="ns")
        self.status_text.config(yscrollcommand=log_scroll.set)

        self._log("Ready. Load the model files, pick a device, and press Start.")

    # ------------------------------------------------------------------ logging / UI helpers

    def _log(self, message: str):
        print(message, flush=True)
        self.root.after(0, self._log_ui, message)

    def _log_ui(self, message: str):
        self.status_text.config(state="normal")
        self.status_text.insert("end", f"{message}\n")
        self.status_text.see("end")
        self.status_text.config(state="disabled")

    def _set_controls_running(self, running: bool):
        state = "disabled" if running else "normal"
        self.start_btn.config(state="disabled" if running else "normal")
        self.stop_btn.config(state="normal" if running else "disabled")
        self.device_entry.config(state="readonly" if running else "normal")
        self.device_var.set(self.camera_device)

    # ------------------------------------------------------------------ effects

    def _refresh_effects_list(self):
        names = self.loader.reload()
        self.effect_names = names
        self.effects_var.set(f"Effects: {len(names)} loaded")
        self._log("Effects reloaded: " + (", ".join(names) if names else "(none)"))
        self._rebuild_bindings_rows()

    def _rebuild_bindings_rows(self):
        for child in self.bindings_rows_frame.winfo_children():
            child.destroy()

        effect_values = ["(None)"] + self.effect_names
        for i, gesture in enumerate(self.gesture_list):
            row = ttk.Frame(self.bindings_rows_frame)
            row.grid(row=i, column=0, sticky="ew", pady=1)
            row.columnconfigure(1, weight=1)
            row.columnconfigure(2, weight=1)

            binding = self.bindings.get(gesture, {"effect": "(None)", "mode": "hold"})

            ttk.Label(row, text=gesture, width=16, anchor="w").grid(
                row=0, column=0, sticky="w", padx=(0, 6))

            mode_var = tk.StringVar(value=binding.get("mode", "hold"))
            mode_cb = ttk.Combobox(row, textvariable=mode_var, values=TRIGGER_MODES,
                                   width=8, state="readonly")
            mode_cb.grid(row=0, column=1, sticky="w", padx=(0, 6))

            effect_var = tk.StringVar(value=binding.get("effect", "(None)"))
            effect_cb = ttk.Combobox(row, textvariable=effect_var, values=effect_values,
                                     width=22, state="readonly")
            effect_cb.grid(row=0, column=2, sticky="ew")

            # active indicator
            ind = tk.Label(row, text="○", width=2, fg="#999999", bg="#f7f7f7")
            ind.grid(row=0, column=3, sticky="e", padx=(6, 0))

            # store references for updates / saving
            row.mode_var = mode_var
            row.effect_var = effect_var
            row.indicator = ind
            row.gesture = gesture

            # trace changes -> update bindings data immediately
            def make_trace(g=gesture, mv=mode_var, ev=effect_var):
                def trace(*_):
                    self.bindings[g] = {
                        "effect": ev.get(),
                        "mode": mv.get(),
                    }
                return trace
            mode_var.trace_add("write", make_trace())
            effect_var.trace_add("write", make_trace())

    def _update_binding_indicators(self):
        """Highlight rows whose gesture is currently active."""
        if not hasattr(self, "bindings_rows_frame"):
            return
        for child in self.bindings_rows_frame.winfo_children():
            gesture = getattr(child, "gesture", None)
            if gesture is None:
                continue
            st = self.gesture_state.get(gesture, {})
            binding = self.bindings.get(gesture, {})
            mode = binding.get("mode", "hold")
            active = st.get("pressed", False) if mode == "hold" else self.effect_toggles.get(gesture, False)
            ind = getattr(child, "indicator", None)
            if ind is not None:
                ind.config(fg="#2ecc71" if active else "#999999",
                           text="●" if active else "○")

    # ------------------------------------------------------------------ bindings save / reset

    def _save_bindings(self):
        data = {
            "version": 1,
            "bindings": self.bindings,
            "gestures": self.gesture_list,
            "trigger_modes": TRIGGER_MODES,
        }
        try:
            save_bindings(data)
            self.bindings_data = data
            self._log("Bindings saved to gestures.json")
        except Exception as exc:
            messagebox.showerror("Save failed", str(exc))

    def _reset_bindings(self):
        self.bindings = {g: {"effect": "(None)", "mode": "hold"} for g in self.gesture_list}
        self._rebuild_bindings_rows()
        self._log("Bindings reset to defaults")

    # ------------------------------------------------------------------ script importer

    def _import_script(self):
        path = filedialog.askopenfilename(
            title="Import effect script",
            filetypes=[("Python files", "*.py"), ("All files", "*.*")])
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
            messagebox.showerror("Import failed", str(exc))

    # ------------------------------------------------------------------ background capture

    def _request_bg_capture(self):
        if self.background is not None:
            if not messagebox.askyesno("Recapture?", "Overwrite existing background?"):
                return
        self.bg_state = "countdown"
        self.bg_phase_start = time.monotonic()
        self._log("Background recapture started (step out of frame).")

    # ------------------------------------------------------------------ force effect buttons

    def _force_effect(self, effect_name: str, gesture: str = None):
        """Force-activate an effect (debug/test helper).

        If *gesture* is provided, the effect will toggle when that gesture's
        state changes.  If *gesture* is omitted, the effect is activated purely
        via the forced-effects set so it works regardless of bindings.
        """
        if effect_name not in self.loader.instances:
            self._log(f"Effect '{effect_name}' not found")
            return

        # Store the gesture bound to this effect, if we have one
        if gesture:
            self.effect_to_gesture[effect_name] = gesture
        elif effect_name in self.effect_to_gesture:
            # removing the old gesture reference
            pass

        self.forced_effects[effect_name] = True
        self._log(f"Force-activating '{effect_name}' via forced toggle")

    def _release_effect(self, effect_name: str, gesture: str = None):
        """Force-deactivate an effect (debug/test helper)."""
        if effect_name not in self.loader.instances:
            self._log(f"Effect '{effect_name}' not found")
            return

        self.forced_effects[effect_name] = False
        self._log(f"Force-deactivating '{effect_name}' via forced toggle")

    def _release_all_effects(self):
        """Deactivate all forced / active effects (test/debug helper)."""
        for effect_name in self.forced_effects:
            self.forced_effects[effect_name] = False
        for gesture in self.gesture_list:
            st = self.gesture_state[gesture]
            st["pressed"] = False
            st["press_start"] = None
            st["release_start"] = time.monotonic()
            st["just_pressed"] = False
            self.effect_toggles[gesture] = False
        self._log("Released all forced effects.")

    def _toggle_effect(self, effect_name: str):
        """Toggle an effect on/off via a single button."""
        current = self.forced_effects.get(effect_name, False)
        new_state = not current
        self.forced_effects[effect_name] = new_state
        # Update button text
        btn = None
        if effect_name == "goku_teleport":
            btn = getattr(self, "goku_toggle_btn", None)
        elif effect_name == "face_pixelate":
            btn = getattr(self, "face_toggle_btn", None)
        elif effect_name == "face_overlay":
            btn = getattr(self, "overlay_toggle_btn", None)
        elif effect_name == "full_overlay":
            btn = getattr(self, "full_overlay_toggle_btn", None)
        if btn is not None:
            label = effect_name.replace("_", " ").title()
            btn.config(text=f"{label}: {'ON' if new_state else 'OFF'}")
        self._log(f"{effect_name}: {'ON' if new_state else 'OFF'}")

    def _pick_overlay_image(self):
        """Open a file dialog to pick a custom overlay image."""
        path = filedialog.askopenfilename(
            title="Pick overlay image",
            filetypes=[("Image files", "*.png *.jpg *.jpeg *.bmp *.gif"),
                       ("All files", "*.*")],
        )
        if not path:
            return
        try:
            img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
            if img is None:
                self._log(f"Failed to load image: {path}")
                return
            # Update the face_overlay effect's overlay image
            effect = self.loader.instances.get("face_overlay")
            if effect is not None:
                effect.overlay_img = img
            effect2 = self.loader.instances.get("full_overlay")
            if effect2 is not None:
                effect2.overlay_img = img
                self._log(f"Overlay image set: {os.path.basename(path)}")
        except Exception as exc:
            self._log(f"Error loading image: {exc}")

    def _pick_full_overlay_image(self):
        """Open a file dialog to pick a custom full overlay image."""
        path = filedialog.askopenfilename(
            title="Pick full overlay image",
            filetypes=[("Image files", "*.png *.jpg *.jpeg *.bmp *.gif"),
                       ("All files", "*.*")],
        )
        if not path:
            return
        try:
            img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
            if img is None:
                self._log(f"Failed to load image: {path}")
                return
            effect = self.loader.instances.get("full_overlay")
            if effect is not None:
                effect.overlay_img = img
                self._log(f"Full overlay image set: {os.path.basename(path)}")
        except Exception as exc:
            self._log(f"Error loading image: {exc}")

    def _apply_fade(self, event=None):
        try:
            val = float(self.fade_var.get())
            val = max(0.0, val)
        except ValueError:
            val = 1.0
            self.fade_var.set("1.0")
        for eff_name in ("face_overlay", "full_overlay"):
            eff = self.loader.instances.get(eff_name)
            if eff is not None and hasattr(eff, "fade_seconds"):
                eff.fade_seconds = val
        self._log(f"Fade seconds set to {val}")

    def _on_drop_image(self, event):
        # event.data may be a list of paths separated by spaces/braces
        path = event.data.strip().strip("{}")
        if not path:
            return
        try:
            img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
            if img is None:
                self._log(f"Failed to load image: {path}")
                return
            for eff_name in ("face_overlay", "full_overlay"):
                eff = self.loader.instances.get(eff_name)
                if eff is not None:
                    eff.overlay_img = img
            self._log(f"Overlay image set (drag-drop): {os.path.basename(path)}")
        except Exception as exc:
            self._log(f"Error loading image: {exc}")

    # ------------------------------------------------------------------ worker thread (camera + MP + effects)

    def _start(self):
        self.stop_event = threading.Event()
        threading.Thread(target=self._worker, daemon=True).start()
        self._set_controls_running(True)

    def _stop(self):
        if self.stop_event:
            self.stop_event.set()

    def _worker(self):
        """Worker thread: reads camera, runs MediaPipe, detects gestures, applies effects."""
        cap = cv2.VideoCapture(self.camera_device, cv2.CAP_V4L2)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        cap.set(cv2.CAP_PROP_FPS, self.fps)

        self.frame_lock = threading.Lock()
        self.last_frame_time = time.monotonic()

        try:
            # MediaPipe init
            def make_base_options(model):
                return BaseOptions(model_asset_path=os.path.join(HERE, model))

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
            try:
                self.hand_landmarker = HandLandmarker.create_from_options(hand_opts)
                self.segmenter = ImageSegmenter.create_from_options(seg_opts)
                # Face detector for Goku forehead gesture + face pixelation
                face_opts = FaceDetectorOptions(
                    base_options=make_base_options(MODEL_FACE),
                )
                self.face_detector = FaceDetector.create_from_options(face_opts)
                self.models_ready = True
                self._log("MediaPipe models loaded (VIDEO mode).")
            except Exception as exc:
                self._log(f"ERROR initializing MediaPipe: {exc}")
                self.models_ready = False

            # Try to open virtual camera; if not available, run preview-only
            cam = None
            has_vcam = False
            try:
                cam = pyvirtualcam.Camera(width=self.width, height=self.height, fps=self.fps,
                                          device=self.vcam_device,
                                          fmt=pyvirtualcam.PixelFormat.RGB)
                self._log(f"Virtual camera on {self.vcam_device} ({self.width}x{self.height}@{self.fps:.0f}fps)")
                has_vcam = True
            except Exception as exc:
                self._log(f"WARNING: virtual camera unavailable ({exc}) — running preview only")
                has_vcam = False

            while not self.stop_event.is_set():
                t0 = time.monotonic()
                ret, frame = cap.read()
                if not ret:
                    time.sleep(0.01)
                    continue

                # Selfie (mirror) view so gestures feel natural.
                frame = cv2.flip(frame, 1)

                self._process_frame(frame, t0, cam if has_vcam else None)

            if cam is not None:
                cam.close()

        except Exception as exc:  # pragma: no cover - device errors etc.
            self._log(f"ERROR: {exc}")
            self.root.after(0, lambda: self._set_controls_running(False))
        finally:
            cap.release()
            self.models_ready = False
            self.root.after(0, lambda: self._set_controls_running(False))

    def _process_frame(self, frame, t0, cam=None):
        """Process one frame: detect, apply effects, update preview, send to vcam."""
        person_mask = None
        detected_gesture = None
        dt = t0 - self.last_frame_time
        self.last_frame_time = t0
        if dt <= 0 or dt > 0.5:
            dt = 1.0 / self.fps

        timestamp_ms = int(time.monotonic() * 1000)
        now = time.monotonic()

        if self.models_ready:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

            hand_result = self.hand_landmarker.detect_for_video(
                mp_image, timestamp_ms)
            hands = hand_result.hand_landmarks or []

            seg_result = self.segmenter.segment_for_video(
                mp_image, timestamp_ms)
            person_mask = self._person_mask(seg_result, frame.shape[:2])
            if person_mask is None or float(person_mask.mean()) == 0.0:
                # No person detected yet — keep an empty mask so
                # effects can still run (they'll degrade gracefully).
                person_mask = np.zeros(frame.shape[:2], dtype=np.uint8)
                if not hasattr(self, '_seg_debug_done'):
                    self._seg_debug_done = True
                    try:
                        cm = np.asarray(seg_result.category_mask.numpy_view())
                        self._log(f"DEBUG seg: category_mask shape={cm.shape} min={cm.min():.3f} max={cm.max():.3f} mean={cm.mean():.3f}")
                    except Exception as e:
                        self._log(f"DEBUG seg: category_mask error: {e}")

            # Face detection for Goku forehead gesture
            faces = []
            if self.face_detector is not None:
                try:
                    face_result = self.face_detector.detect_for_video(
                        mp_image, timestamp_ms)
                    for detection in face_result.detections:
                        bb = detection.bounding_box
                        faces.append((bb.origin_x, bb.origin_y, bb.width, bb.height))
                except Exception:
                    faces = []

            # --- multi-hand / pose gesture detection ---
            detected_gesture = None
            # Pose gestures take priority when both hands present
            if len(hands) >= 2:
                if hands_touch_at_chest(hands, self.width, self.height, person_mask):
                    detected_gesture = "two_hands_chest"
                elif joined_palms(hands, self.width, self.height):
                    detected_gesture = "joined_palms"
            # Single-hand gestures
            if detected_gesture is None and len(hands) >= 1:
                single = classify_gesture(hands[0])
                if single in ("two_finger_seal", "open_palm",
                              "closed_fist", "pointing_index"):
                    detected_gesture = single
            # Goku forehead (hand + face)
            if detected_gesture is None and len(hands) >= 1 and faces:
                if fingers_on_forehead(hands, faces, self.width, self.height):
                    detected_gesture = "fingers_forehead"

            if detected_gesture:
                self.last_detected_gesture = detected_gesture
                self.last_detected_time = now
                if not hasattr(self, '_gesture_first_log') or \
                   self._gesture_first_log != detected_gesture:
                    self._gesture_first_log = detected_gesture
                    mnz = int(np.count_nonzero(person_mask)) if person_mask is not None else -1
                    self._log(f"Gesture detected: {detected_gesture} (mask pixels: {mnz})")
            else:
                # Clear detection after 1 second of no hand
                if now - self.last_detected_time > 1.0:
                    self.last_detected_gesture = None

        # Update gesture status label (from worker thread via root.after)
        if self.last_detected_gesture:
            self.root.after(0, self.gesture_status_var.set,
                            f"Hand: {self.last_detected_gesture}")
        else:
            self.root.after(0, self.gesture_status_var.set,
                            "Hand: not detected")

        # --- gesture debounce / toggle logic
        for gesture in self.gesture_list:
            st = self.gesture_state[gesture]
            detected = (detected_gesture == gesture)
            st["just_pressed"] = False

            # Pose-based gestures use a gate (arm/release) to detect
            # the transition into active. pressed tracks whether the
            # pose is currently being performed.
            if gesture in self.gesture_gates:
                gate = self.gesture_gates[gesture]
                just_pressed = gate.update(detected, now)
                st["just_pressed"] = just_pressed

                if just_pressed:
                    st["pressed"] = True
                    st["press_start"] = now
                elif detected:
                    st["pressed"] = True
                    st["release_start"] = None
                else:
                    # Pose not detected: apply release grace so a
                    # momentary landmark flicker doesn't kill the effect.
                    if st["release_start"] is None:
                        st["release_start"] = now
                    if (now - st["release_start"]) >= GESTURE_RELEASE_SECONDS:
                        st["pressed"] = False
                        st["release_start"] = None
                active_signal = just_pressed or st["pressed"]
            else:
                if detected:
                    if st["press_start"] is None:
                        st["press_start"] = now
                    if not st["pressed"] and st["press_start"] is not None \
                            and (now - st["press_start"]) >= GESTURE_HOLD_SECONDS:
                        st["pressed"] = True
                        st["just_pressed"] = True
                    st["release_start"] = None
                else:
                    if st["pressed"]:
                        if st["release_start"] is None:
                            st["release_start"] = now
                        if (now - st["release_start"]) >= GESTURE_RELEASE_SECONDS:
                            st["pressed"] = False
                            st["press_start"] = None
                            st["release_start"] = None
                    else:
                        st["press_start"] = None
                        st["release_start"] = None
                active_signal = st["pressed"]

        # --- apply effects
        out = frame.copy()
        # Guard against the same effect instance being applied
        # twice in one frame (e.g. bound to multiple gestures),
        # which would overwrite its internal state.
        applied_effects = set()

        # Collect every effect that could be active: those bound to a gesture,
        # plus those force-toggled via the On/Off buttons.
        candidate_effects = set()
        for gesture in self.gesture_list:
            binding = self.bindings.get(gesture, {})
            effect_name = binding.get("effect", "(None)")
            if effect_name != "(None)":
                candidate_effects.add(effect_name)
        for k in self.forced_effects:
            candidate_effects.add(k)

        # Face pixelate runs first on the clean frame; overlays draw
        # afterwards, so faces inside overlay art aren't detected/censored.
        # face_pixelate needs ``raw_frame`` to find real user faces.
        def _effect_priority(name):
            if name == "face_pixelate":
                return 0
            if name in ("face_overlay", "full_overlay"):
                return 2
            return 1
        for effect_name in sorted(candidate_effects, key=_effect_priority):
            if effect_name == "(None)" or effect_name not in self.loader.instances:
                continue
            if effect_name in applied_effects:
                continue
            applied_effects.add(effect_name)

            # Determine if active from gesture binding AND/OR forced toggle.
            active = False

            # 1) Forced button toggle takes precedence for button-driven effects.
            active = active or self.forced_effects.get(effect_name, False)

            # 2) Merge gesture state if this effect has a binding (e.g. Goku on
            # two_hands_chest). Face pixelate is button-only unless bound.
            for gesture in self.gesture_list:
                binding = self.bindings.get(gesture, {})
                if binding.get("effect", "(None)") == effect_name:
                    mode = binding.get("mode", "hold")
                    st = self.gesture_state[gesture]
                    if mode == "hold":
                        active = active or st["pressed"]
                    else:
                        active = active or self.effect_toggles.get(gesture, False)
                        if st["just_pressed"]:
                            self.effect_toggles[gesture] = not self.effect_toggles.get(gesture, False)
                            active = active or self.effect_toggles[gesture]
                    break  # effect bound to at most one gesture

            effect = self.loader.instances[effect_name]
            try:
                effect_apply = effect.apply
                try:
                    out = effect_apply(out, self.background, person_mask, active, dt, raw_frame=frame)
                except TypeError:
                    out = effect_apply(out, self.background, person_mask, active, dt)
                if active:
                    self._log(f"Effect '{effect_name}' ACTIVE (mask={'ok' if person_mask is not None else 'NONE'}, bg={'ok' if self.background is not None else 'NONE'})")
            except Exception as exc:  # pragma: no cover - keep studio running
                self._log(f"Effect '{effect_name}' error: {exc}")

        # --- background capture state machine
        preview_frame = out.copy()  # always a copy for UI overlays
        if self.bg_state == "countdown":
            elapsed = now - self.bg_phase_start
            remaining = BG_COUNTDOWN_SECONDS - elapsed
            if remaining > 0:
                self._draw_overlay(preview_frame,
                                   f"Step out of frame: {math.ceil(remaining)}")
            else:
                self.bg_state = "capturing"
                self.bg_frames = []
                self.bg_phase_start = now
                self._draw_overlay(preview_frame, "Capturing background...")
        elif self.bg_state == "capturing":
            self.bg_frames.append(frame.copy())
            self._draw_overlay(preview_frame,
                               f"Capturing background... {len(self.bg_frames)}/{BG_CAPTURE_FRAMES}")
            if len(self.bg_frames) >= BG_CAPTURE_FRAMES:
                stack = np.stack(self.bg_frames, axis=0)
                self.background = np.median(stack, axis=0).astype(np.uint8)
                self.bg_state = "idle"
                self.bg_frames = []
                self.bg_status_var.set("Background: captured")
                self._log("Background captured (median frame).")

        # On-screen gesture feedback (UI preview only, not the cam output)
        if self.last_detected_gesture:
            active_bindings = [
                g for g in self.gesture_list
                if self.bindings.get(g, {}).get("effect", "(None)") != "(None)"
                and self.bindings.get(g, {}).get("effect", "(None)")
                in self.loader.instances
            ]
            is_bound = self.last_detected_gesture in active_bindings
            tag = self.last_detected_gesture
            if is_bound:
                tag += " → EFFECT ACTIVE" if self.gesture_state.get(
                    self.last_detected_gesture, {}).get("pressed", False) else " → bound"
            self._draw_overlay(preview_frame, f"GESTURE: {tag}")

        # --- virtual cam output (RGB) — clean, no UI overlays
        out_rgb = cv2.cvtColor(out, cv2.COLOR_BGR2RGB)
        if cam is not None:
            cam.send(out_rgb)

        # --- preview holder (UI polls this)
        with self.frame_lock:
            self.latest_preview = preview_frame

    # ------------------------------------------------------------------ helpers

    @staticmethod
    def _person_mask(seg_result, frame_shape: Optional[Tuple[int, int]] = None) -> np.ndarray:
        """Convert ImageSegmenter output to a uint8 person mask (255 = person).

        Safely squeezes the category_mask and verifies person vs. background
        polarity so the user is never stuck permanently transparent or opaque.
        Never returns None — returns an all-zeros mask on failure so effects
        can degrade gracefully.
        """
        empty: np.ndarray = np.zeros(frame_shape or (480, 640), dtype=np.uint8)
        if seg_result is None:
            return empty
        arr = None
        # Mediapipe's selfie_segmenter may expose category_mask (often None for
        # this model) and/or confidence_masks (a list). Try both so the mask
        # is never silently dropped.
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
        # category_mask: 0 = background, 1 = person. Verify polarity by sampling
        # the corners (expected background) versus the centre (expected person).
        corners = [arr[0, 0], arr[0, w - 1], arr[h - 1, 0], arr[h - 1, w - 1]]
        center = arr[h // 2, w // 2]
        if np.mean(corners) > 0.5 and center < 0.5:
            arr = 1.0 - arr  # invert: mask was background=1
        person_mask = (arr > 0.5).astype(np.uint8) * 255
        # Soft edges so effect boundaries blend naturally.
        person_mask = cv2.GaussianBlur(person_mask, (0, 0), 8)
        return person_mask

    @staticmethod
    def _draw_overlay(frame: np.ndarray, text: str):
        """Draw a centered status overlay on a BGR frame (in place)."""
        h, w = frame.shape[:2]
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = 1.0
        thickness = 2
        (tw, th), _ = cv2.getTextSize(text, font, scale, thickness)
        x = (w - tw) // 2
        y = (h + th) // 2
        cv2.rectangle(frame, (x - 10, y - th - 10), (x + tw + 10, y + 10),
                      (0, 0, 0), -1)
        cv2.putText(frame, text, (x, y), font, scale, (0, 255, 255), thickness,
                    cv2.LINE_AA)

    # ------------------------------------------------------------------ preview poll (UI thread)

    def _poll_preview(self):
        if self.frame_lock is None:
            self.root.after(33, self._poll_preview)
            return
        with self.frame_lock:
            frame = None if self.latest_preview is None else self.latest_preview.copy()
        if frame is not None:
            self._draw_preview(frame)
        # refresh indicators ~15fps
        self._update_binding_indicators()
        self.root.after(33, self._poll_preview)

    def _draw_preview(self, frame: np.ndarray):
        canvas_w = int(self.preview_canvas.winfo_width()) or 640
        canvas_h = int(self.preview_canvas.winfo_height()) or 480
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(rgb)
        img = img.resize((canvas_w, canvas_h), Image.LANCZOS)
        photo = ImageTk.PhotoImage(img)
        if self.canvas_image is None:
            self.canvas_image = self.preview_canvas.create_image(
                canvas_w // 2, canvas_h // 2, image=photo)
        else:
            self.preview_canvas.itemconfig(self.canvas_image, image=photo)
        # keep a reference so it isn't garbage-collected
        self.preview_canvas._photo = photo


# --------------------------------------------------------------------------- simple gate for pose gestures

class _Gate:
    """Detects rising edge of a pose with an arming delay to avoid flicker."""

    def __init__(self, arm_seconds: float = 0.15):
        self.armed = False
        self.armed_at = 0.0
        self.arm_seconds = arm_seconds
        self.last = False

    def update(self, detected: bool, now: float) -> bool:
        if detected:
            if not self.armed:
                self.armed = True
                self.armed_at = now
                return False
            if not self.last and (now - self.armed_at) >= self.arm_seconds:
                self.last = True
                return True
        else:
            self.armed = False
            self.armed_at = 0.0
            self.last = False
        return False


# --------------------------------------------------------------------------- entry point

def main():
    if not _TK_AVAILABLE or tk is None:
        raise SystemExit("Tkinter GUI dependencies are not installed. Use app_qt.py (Qt version) instead.")
    root = TkinterDnD.Tk() if TkinterDnD is not None else tk.Tk()
    app = AyecamApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()