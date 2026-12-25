"""Full Camera Overlay effect for Ayecam.

Overlays an image (PNG/JPG) over the entire camera frame when active.
Toggle on/off via UI button. Supports fade in/out.

Plugin contract (see effects/__init__.py):

    class FullOverlayEffect(Effect):
        name = "full_overlay"

        def apply(self, frame, background, person_mask, active, dt) -> np.ndarray:
            ...
"""

import os
import time
import cv2
import numpy as np

from engine.effects.base import Effect

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_IMAGE_PATH = os.path.join(HERE, "assets", "substitution_log.png")


class FullOverlayEffect(Effect):
    name = "full_overlay"

    def __init__(self):
        self.overlay_img = None
        self.fade_seconds = 1.0
        self.active_since = None
        self.inactive_since = time.monotonic()
        if os.path.exists(DEFAULT_IMAGE_PATH):
            self.overlay_img = cv2.imread(DEFAULT_IMAGE_PATH, cv2.IMREAD_UNCHANGED)

    def _alpha_factor(self, active, now):
        if active:
            if self.active_since is None:
                self.active_since = now
            self.inactive_since = None
            elapsed = now - self.active_since
            if self.fade_seconds <= 0:
                return 1.0
            return min(1.0, elapsed / self.fade_seconds)
        else:
            if self.inactive_since is None:
                self.inactive_since = now
            self.active_since = None
            elapsed = now - self.inactive_since
            if self.fade_seconds <= 0:
                return 0.0
            return max(0.0, 1.0 - elapsed / self.fade_seconds)

    def apply(self, frame, background, person_mask, active, dt, raw_frame=None):
        if self.overlay_img is None:
            return frame

        out = frame.copy()
        H, W = frame.shape[:2]
        if H == 0 or W == 0:
            return frame

        now = time.monotonic()
        factor = self._alpha_factor(active, now)
        if factor <= 0:
            return frame

        resized = cv2.resize(self.overlay_img, (W, H), interpolation=cv2.INTER_AREA)

        if resized.shape[2] == 4:
            alpha = (resized[:, :, 3] / 255.0) * factor
            alpha = np.stack([alpha] * 3, axis=-1)
            overlay_rgb = resized[:, :, :3]
            blended = (overlay_rgb.astype(np.float32) * alpha +
                       out.astype(np.float32) * (1.0 - alpha))
            return blended.astype(np.uint8)
        else:
            return cv2.addWeighted(resized[:, :, :3], factor, out, 1.0 - factor, 0)
