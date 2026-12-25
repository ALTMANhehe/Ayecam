"""Gesture detection helpers, bindings persistence, and pose gate."""

from __future__ import annotations

import json
import os

import numpy as np

from app.config import BUILT_IN_GESTURES, GESTURES_FILE, TRIGGER_MODES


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
