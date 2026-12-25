"""Disappear effect for Ayecam.

Manually hides the user by fading the live camera frame toward the captured
background snapshot, and brings the user back when toggled off. Completely
independent of the Add PNG effect: PNGs can be added/removed while you stay
visible, and you can disappear/appear at any time with your own toggle.

Plugin contract (see effects/__init__.py)::

    class DisappearEffect(Effect):
        name = "disappear"

        def apply(self, frame, background, person_mask, active, dt,
                  raw_frame=None) -> np.ndarray:
            ...
"""

import cv2
import numpy as np

from engine.effects.base import Effect


class DisappearEffect(Effect):
    name = "disappear"

    def __init__(self):
        self.fade_seconds = 0.45
        self._alpha = 0.0  # 0 = fully visible, 1 = fully replaced by background
        self.status = "Disappear: off"

    def set_fade_seconds(self, seconds):
        try:
            self.fade_seconds = max(0.0, float(seconds))
        except (TypeError, ValueError):
            pass

    def apply(self, frame, background, person_mask, active, dt, raw_frame=None):
        step_dt = float(dt) if dt else 0.016
        step = (step_dt / self.fade_seconds) if self.fade_seconds > 0 else 1.0
        if active:
            self._alpha = min(1.0, self._alpha + step)
        else:
            self._alpha = max(0.0, self._alpha - step)

        if self._alpha <= 0.0:
            self.status = "Disappear: off"
            return frame

        if background is None:
            self.status = "Disappear: background not captured"
            return frame

        snap = background
        if snap.shape[:2] != frame.shape[:2]:
            snap = cv2.resize(snap, (frame.shape[1], frame.shape[0]),
                              interpolation=cv2.INTER_AREA)
        a = self._alpha
        self.status = ("Disappear: ON" if active else "Disappear: reappearing")
        return (snap.astype(np.float32) * a
                + frame.astype(np.float32) * (1.0 - a)).astype(np.uint8)
