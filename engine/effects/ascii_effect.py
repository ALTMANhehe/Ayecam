"""ASCII silhouette effect for Ayecam.

Renders the segmented person as white ASCII characters on a black canvas,
based on frame brightness. Uses the existing person segmentation mask
(no extra models).
"""

import cv2
import numpy as np

from engine.effects.base import Effect, mask_alpha

ASCII_RAMP = " .:-=+*#%@"
STEP_X = 5
STEP_Y = 6
CHAR_SCALE = 0.28
CHAR_THICKNESS = 1
BG_COLOR = (0, 0, 0)
ASCII_COLOR = (255, 255, 255)


class AsciiEffect(Effect):
    name = "ascii"

    def __init__(self):
        self.ramp = ASCII_RAMP
        self.step_x = STEP_X
        self.step_y = STEP_Y
        self.char_scale = CHAR_SCALE
        self.thickness = CHAR_THICKNESS
        self.color = ASCII_COLOR
        self.bg = BG_COLOR
        self.font = cv2.FONT_HERSHEY_SIMPLEX

    def apply(self, frame, background, person_mask, active, dt, raw_frame=None):
        if not active or frame is None:
            return frame

        h, w = frame.shape[:2]
        canvas = np.full((h, w, 3), self.bg, dtype=np.uint8)

        alpha = mask_alpha(person_mask)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        ys = np.arange(0, h, self.step_y)
        xs = np.arange(0, w, self.step_x)
        if ys.size == 0 or xs.size == 0:
            return canvas
        grid_y, grid_x = np.meshgrid(ys, xs, indexing="ij")

        if alpha is not None:
            visible = alpha[grid_y, grid_x] > 0.5
        else:
            # No segmentation mask available: fall back to full-frame ASCII.
            visible = np.ones(grid_y.shape, dtype=bool)

        if not visible.any():
            return canvas

        brightness = gray[grid_y, grid_x].astype(np.float32)
        n = len(self.ramp)
        idx = (brightness * (n / 256.0)).astype(np.int32)
        np.clip(idx, 0, n - 1, out=idx)

        px = grid_x[visible]
        py = grid_y[visible]
        ci = idx[visible]

        for x, y, i in zip(px.tolist(), py.tolist(), ci.tolist()):
            ch = self.ramp[i]
            if ch == " ":
                continue
            cv2.putText(canvas, ch, (int(x), int(y)), self.font,
                        self.char_scale, self.color, self.thickness, cv2.LINE_AA)

        return canvas
