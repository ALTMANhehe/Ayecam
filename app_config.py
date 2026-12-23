"""Shared paths and constants for Ayecam."""

from __future__ import annotations

import os
import sys
from pathlib import Path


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
