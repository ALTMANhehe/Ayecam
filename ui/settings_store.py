"""Settings/persistence helpers.

Ownership (split plan): Person B (UI/settings).
This module currently holds shared constants/helpers; app_qt.py still owns
_load_settings/_save_settings until the full UI split lands.
"""

from __future__ import annotations

import json
import os
import threading

import cv2
import numpy as np

from pipeline import platform as platform_layer
from app.config import HERE, WRITABLE_DIR, CONFIG_DIR

_sounds_default = os.path.join(CONFIG_DIR, "sounds.json")
_sounds_legacy = os.path.join(WRITABLE_DIR, "sounds.json")
SOUNDS_FILE = _sounds_default if os.path.exists(_sounds_default) else _sounds_legacy
SETTINGS_FILE = os.path.join(WRITABLE_DIR, "settings.json")
PRESETS_FILE = os.path.join(WRITABLE_DIR, "presets.json")
API_PORT = 8765
ALERT_SOUND = os.path.join(HERE, "sounds", "alert-6-by-vj.mp3")


def load_settings(vcam_default: str = "") -> dict:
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
        "vcam_device": vcam_default,
        "selector_mode": "preview",          # "preview" | "greenscreen"
        "chroma_similarity": 0.35,           # 0..1
        "gestures_enabled": True,            # enable/disable hand gesture effects
        "air_draw_enabled": False,           # pinch-to-draw overlay
        "air_draw_mode": "draw",            # draw | erase | auto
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

    if "air_draw_enabled" in defaults:
        defaults["air_draw_enabled"] = bool(defaults["air_draw_enabled"])
    raw = defaults.get("air_draw_mode", "draw")
    if raw not in ("draw", "erase", "auto"):
        raw = "draw"
    defaults["air_draw_mode"] = raw
    raw = defaults.get("air_draw_color", (255, 255, 255))
    if isinstance(raw, (list, tuple)) and len(raw) == 3:
        try:
            defaults["air_draw_color"] = tuple(max(0, min(255, int(v))) for v in raw)
        except (TypeError, ValueError):
            defaults["air_draw_color"] = (255, 255, 255)
    else:
        defaults["air_draw_color"] = (255, 255, 255)
    try:
        defaults["air_draw_thickness"] = max(1, min(60, int(defaults.get("air_draw_thickness", 4))))
    except (TypeError, ValueError):
        defaults["air_draw_thickness"] = 4
    return defaults



def save_settings(settings: dict, path: str = SETTINGS_FILE) -> None:
    import json

    with open(path, "w", encoding="utf-8") as fh:
        json.dump(settings, fh, indent=2)


_sound_procs: list = []
_sound_lock = threading.Lock()


def _prune_sound_procs():
    with _sound_lock:
        _sound_procs[:] = [p for p in _sound_procs if p.poll() is None]


def _play_sound_file(path: str) -> bool:
    """Play *path* in a fresh player process."""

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
