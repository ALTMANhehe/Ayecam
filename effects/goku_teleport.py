"""Goku Comic Teleport effect.

Triggered by the two-hands-on-chest gesture. While the gesture is held, the
user's segmented silhouette is swapped with the captured background in a
single sharp cut, framed by animated vertical ink and light streaks
(comic-style speed lines). Release the gesture and the exact same streak
animation plays in reverse: you materialize (streaks drift downward into
you) instead of vanishing.

Hold-to-vanish semantics: you stay disappeared for as long as the
gesture (or Force On) is active. The streaks linger for ~0.3 second after
you vanish, then fade out while you stay gone. On release (Force Off),
the same 0.3s hold + 0.2s fade plays as you reappear.

The disappeared frame is captured once on the rising edge (the moment you
vanished) and stays frozen for the whole duration, so you stay hidden even
if you move around while vanished.

Plugin contract (see effects/__init__.py):

    class GokuTeleportEffect(Effect):
        name = "goku_teleport"

        def apply(self, frame, background, person_mask, active, dt) -> np.ndarray:
            ...
"""

import math

import cv2
import numpy as np

from effect_base import Effect

STREAK_SPEED = 1000.0     # pixels per second the streaks drift
STREAK_HOLD_SECONDS = 0.3 # streaks stay full-strength this long after you vanish
STREAK_FADE_SECONDS = 0.2 # streaks fade out over this many seconds


def _streak_strength(age: float) -> float:
    """Opacity envelope: full for the hold window, then linear fade to 0."""
    if age <= STREAK_HOLD_SECONDS:
        return 1.0
    fade_progress = (age - STREAK_HOLD_SECONDS) / STREAK_FADE_SECONDS
    return max(0.0, 1.0 - fade_progress)


class _GokuTeleport:
    """Sharp-cut teleport with animated ink/light streaks around the person."""

    def __init__(self, frame, background, mask):
        height, width = frame.shape[:2]

        # Normalize mask to float32 in [0, 1] regardless of caller dtype
        m = mask.astype(np.float32)
        if m.max() > 1.0:
            m = m / 255.0
        self.vanish_mask = m  # (H, W) float32

        # Whole background replaces the frame: when you vanish, the entire
        # frame is swapped for the captured background image (the whole
        # background goes on top), not just your silhouette.
        out = background.copy()
        self.disappeared = out

        # Streak area: a band around your silhouette bounding box.
        points = cv2.findNonZero((self.vanish_mask > 0.04).astype(np.uint8))
        if points is None:
            self.streaks = []
            self.streak_area = None
            return
        x, y, w, h = cv2.boundingRect(points)
        pad_x = max(8, round(w * 0.10))
        pad_y = max(8, round(h * 0.15))
        # +3 on right/bottom so the shadow offset (x+2, y+3) never clips.
        self.streak_area = (
            max(0, x - pad_x), max(0, y - pad_y),
            min(width, x + w + pad_x + 3),
            min(height, y + h + pad_y + 3),
        )

        rng = np.random.default_rng(7331)
        count = max(10, min(15, round(w / 12)))  # 10-15 streaks
        self.streaks = []
        for _ in range(count):
            line_x = int(round(x + rng.uniform(0, w)))
            start_y = int(round(y + rng.uniform(-h * 0.2, h * 1.2)))
            length = max(14, int(round(h * rng.uniform(0.35, 1.05))))
            thickness = 1  # thinnest possible (0.5px not supported, use 1)
            dark = bool(rng.random() < 0.5)
            self.streaks.append((line_x, start_y, length, thickness, dark))

    def _draw_streaks(self, base: np.ndarray, age: float, appearing: bool) -> np.ndarray:
        """Draw streaks over `base`."""
        out = base
        if not self.streaks or self.streak_area is None:
            return out

        strength = _streak_strength(age)
        if strength <= 0.0:
            return out

        left, top, right, bottom = self.streak_area
        region = out[top:bottom, left:right]
        ink = region.copy()
        drift = (age * STREAK_SPEED) % (bottom - top) if bottom > top else 0.0
        # Vanish: up. Appear: down (exact reverse).
        offset = int(round(drift)) if appearing else int(round(-drift))
        for line_x, start_y, length, thickness, dark in self.streaks:
            x_pos = line_x - left
            y_pos = start_y - top + offset
            end_y = y_pos + length
            if dark:
                cv2.line(ink, (x_pos, y_pos), (x_pos, end_y),
                         (42, 45, 52), thickness, cv2.LINE_AA)
            else:
                cv2.line(ink, (x_pos + 2, y_pos + 3), (x_pos + 2, end_y - 2),
                         (62, 64, 69), thickness, cv2.LINE_AA)
                cv2.line(ink, (x_pos, y_pos), (x_pos, end_y),
                         (237, 246, 255), thickness, cv2.LINE_AA)
        cv2.addWeighted(ink, strength, region, 1.0 - strength, 0, dst=region)
        return out

    def render(self, age: float) -> np.ndarray:
        """Disappeared frame (frozen snapshot) + streaks. Streaks hold 0.3s, fade over 0.2s."""
        return self._draw_streaks(self.disappeared.copy(), age, appearing=False)

    def render_appearing(self, frame: np.ndarray, age: float) -> np.ndarray:
        """Live frame + streaks, mirrored on release. Same hold/fade timing."""
        return self._draw_streaks(frame.copy(), age, appearing=True)


class GokuTeleportEffect(Effect):
    name = "goku_teleport"

    def __init__(self):
        self.teleport = None      # vanishing snapshot (while active)
        self.was_active = False
        self.age = 0.0            # seconds since you vanished
        self.returning = False    # True while the reappear animation plays
        self.return_age = 0.0     # seconds since release
        self.return_streaks = None  # streak layout reused for the reappear

    def _reset_return(self):
        self.returning = False
        self.return_age = 0.0
        self.return_streaks = None

    def apply(self, frame, background, person_mask, active, dt):
        out = frame.copy()

        if background is None or person_mask is None:
            self.teleport = None
            self.age = 0.0
            self._reset_return()
            self.was_active = active
            return out

        # Rising edge: you vanish. Snapshot the frame once.
        if active and not self.was_active:
            self.age = 0.0
            self._reset_return()
            try:
                self.teleport = _GokuTeleport(frame, background, person_mask)
            except Exception:
                self.teleport = None

        # Falling edge: you come back — same streak animation, mirrored.
        elif not active and self.was_active:
            if self.teleport is not None:
                self.returning = True
                self.return_age = 0.0
                try:
                    fresh = _GokuTeleport(frame, background, person_mask)
                    self.return_streaks = (
                        fresh if (fresh.streaks and fresh.streak_area is not None)
                        else self.teleport
                    )
                except Exception:
                    self.return_streaks = self.teleport
                self.teleport = None
                self.age = 0.0

        self.was_active = active

        if active:
            if self.teleport is None:
                return out
            # You are gone. Streaks drift up, hold 0.3s, then fade out.
            self.age += dt
            return self.teleport.render(self.age)

        # Reappear animation (Force Off): live frame + streaks drifting
        # down into you, same 0.3s hold + 0.2s fade as vanishing.
        if self.returning:
            self.return_age += dt
            total = STREAK_HOLD_SECONDS + STREAK_FADE_SECONDS
            if self.return_age >= total or self.return_streaks is None:
                self._reset_return()
                return out
            try:
                return self.return_streaks.render_appearing(frame, self.return_age)
            except Exception:
                self._reset_return()
                return out

        # Idle: normal live frame, no animation.
        self.teleport = None
        self.age = 0.0
        return out
