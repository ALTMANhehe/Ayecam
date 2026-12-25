"""Goku Teleport effect for Ayecam (original implementation).

While active, the live person is replaced by a frozen copy of the captured
background, giving a hard-cut disappearance. A burst of tapered vertical
speed lines sweeps through the silhouette area as the cut happens, then
settles and fades while the person stays gone. When the effect turns off,
the same burst is replayed over the live frame with the lines travelling
the opposite way, so reappearing reads as the reverse of vanishing.

Hold-to-vanish semantics: the frozen backdrop is held for the whole active
period. Releasing the gesture (or switching the effect off) plays the
short return burst, after which the live feed continues untouched.

Plugin contract (see effects/__init__.py):

    class GokuTeleportEffect(Effect):
        name = "goku_teleport"

        def apply(self, frame, background, person_mask, active, dt,
                  raw_frame=None) -> np.ndarray:
            ...
"""

import cv2
import numpy as np

from engine.effects.base import Effect

# Burst timing (seconds). The lines hold at full strength briefly, then
# ease out with a squared falloff.
BURST_HOLD_SECONDS = 0.28
BURST_FADE_SECONDS = 0.24
BURST_TOTAL_SECONDS = BURST_HOLD_SECONDS + BURST_FADE_SECONDS

# How fast the line pattern scrolls, in pixels per second.
SCROLL_SPEED_PX = 1000.0

# Line colours in BGR order — all black.
INK_COLOR = (0, 0, 0)
CORE_COLOR = (0, 0, 0)
HALO_COLOR = (0, 0, 0)


def _mask_alpha(mask: np.ndarray) -> np.ndarray:
    """Return the segmentation mask as float32 alpha in [0, 1]."""
    alpha = mask.astype(np.float32)
    peak = float(alpha.max()) if alpha.size else 0.0
    if peak > 1.0:
        alpha = alpha / 255.0
    return np.clip(alpha, 0.0, 1.0)


def _person_bounds(alpha: np.ndarray):
    """Bounding box (x, y, w, h) of confident person pixels, or None."""
    rows, cols = np.nonzero(alpha > 0.25)
    if rows.size == 0:
        return None
    x0, x1 = int(cols.min()), int(cols.max())
    y0, y1 = int(rows.min()), int(rows.max())
    return x0, y0, x1 - x0 + 1, y1 - y0 + 1


def _burst_strength(elapsed: float) -> float:
    """Opacity envelope: full during the hold, squared fade afterwards."""
    if elapsed <= BURST_HOLD_SECONDS:
        return 1.0
    progress = (elapsed - BURST_HOLD_SECONDS) / BURST_FADE_SECONDS
    progress = min(1.0, max(0.0, progress))
    return (1.0 - progress) ** 2


class _StreakBurst:
    """A fixed pattern of tapered speed lines laid over the silhouette."""

    def __init__(self, bounds, frame_shape):
        x, y, w, h = bounds
        frame_h, frame_w = frame_shape[:2]

        # Work area: the silhouette box grown by a margin on every side so
        # lines can spill past the outline. A 6px guard keeps strokes and
        # their halos from ever clipping at the region edge.
        margin_x = max(10, round(w * 0.16))
        margin_y = max(10, round(h * 0.20))
        self.left = max(0, x - margin_x)
        self.top = max(0, y - margin_y)
        self.right = min(frame_w, x + w + margin_x + 6)
        self.bottom = min(frame_h, y + h + margin_y + 6)

        # Deterministic per-vanish layout, seeded from the silhouette so
        # repeat triggers in the same spot look identical frame to frame.
        seed = (x * 73856093) ^ (y * 19349663) ^ (w * 83492791) ^ (h * 2971215073)
        rng = np.random.default_rng(seed & 0xFFFFFFFF)

        count = int(min(16, max(8, round(w / 9))))
        columns = np.sort(rng.uniform(x, x + w, size=count))
        self.lines = []
        for column_x in columns:
            start_y = y + rng.uniform(-0.25, 1.15) * h
            length = max(12.0, rng.uniform(0.3, 1.15) * h)
            width = int(rng.choice([1, 1, 2, 2, 3]))
            bright = bool(rng.random() < 0.55)
            self.lines.append((float(column_x), float(start_y), float(length), width, bright))

    def _stroke(self, layer, x_pos, y_pos, length, width, colour):
        """Draw one tapered line as three segments of shrinking thickness."""
        px = int(round(x_pos))
        py = int(round(y_pos))
        head_y = py + int(round(length * 0.55))
        mid_y = py + int(round(length * 0.85))
        tail_y = py + int(round(length))
        cv2.line(layer, (px, py), (px, head_y), colour, width, cv2.LINE_AA)
        cv2.line(layer, (px, head_y), (px, mid_y), colour, max(1, width - 1), cv2.LINE_AA)
        cv2.line(layer, (px, mid_y), (px, tail_y), colour, 1, cv2.LINE_AA)

    def render(self, base: np.ndarray, elapsed: float, rising: bool) -> np.ndarray:
        """Composite the burst over ``base``.

        ``rising`` selects the scroll direction: lines climb while the
        person vanishes and sink while they return.
        """
        out = base.copy()
        if not self.lines:
            return out

        strength = _burst_strength(elapsed)
        if strength <= 0.0:
            return out

        region_h = self.bottom - self.top
        region_w = self.right - self.left
        if region_h <= 0 or region_w <= 0:
            return out

        layer = out[self.top:self.bottom, self.left:self.right].copy()
        travelled = (elapsed * SCROLL_SPEED_PX) % region_h
        offset = int(round(travelled)) if rising else -int(round(travelled))

        for line_x, start_y, length, width, bright in self.lines:
            x_pos = line_x - self.left
            y_pos = int(round(start_y - self.top)) + offset
            if bright:
                # Wide soft halo first (offset like a cast shadow), then
                # the bright core on top.
                self._stroke(layer, x_pos + 3, y_pos + 4, length - 4,
                             width + 2, HALO_COLOR)
                self._stroke(layer, x_pos, y_pos, length, width, CORE_COLOR)
            else:
                self._stroke(layer, x_pos, y_pos, length, width, INK_COLOR)

        region = out[self.top:self.bottom, self.left:self.right]
        cv2.addWeighted(layer, strength, region, 1.0 - strength, 0, dst=region)
        return out


class GokuTeleportEffect(Effect):
    name = "goku_teleport"

    def __init__(self):
        self._frozen = None        # backdrop snapshot held while vanished
        self._burst = None         # line layout for the current vanish
        self._was_active = False
        self._gone_for = 0.0       # seconds since the vanish cut
        self._returning = False    # True during the reappear burst
        self._return_for = 0.0     # seconds since release

    def _clear_return(self):
        self._returning = False
        self._return_for = 0.0

    def apply(self, frame, background, person_mask, active, dt, raw_frame=None):
        out = frame.copy()
        if background is None or person_mask is None:
            self._frozen = None
            self._burst = None
            self._gone_for = 0.0
            self._clear_return()
            self._was_active = active
            return out

        # Rising edge: capture the backdrop once and lay out the burst.
        if active and not self._was_active:
            self._gone_for = 0.0
            self._clear_return()
            bounds = _person_bounds(_mask_alpha(person_mask))
            self._burst = _StreakBurst(bounds, frame.shape) if bounds else None
            self._frozen = background.copy()

        # Falling edge: hand the same layout to the return burst.
        elif not active and self._was_active:
            if self._frozen is not None:
                if self._burst is None:
                    bounds = _person_bounds(_mask_alpha(person_mask))
                    if bounds:
                        self._burst = _StreakBurst(bounds, frame.shape)
                self._returning = self._burst is not None
                self._return_for = 0.0
            self._frozen = None
            self._gone_for = 0.0

        self._was_active = active

        if active:
            if self._frozen is None:
                return out
            self._gone_for += dt
            if self._burst is None:
                return self._frozen.copy()
            return self._burst.render(self._frozen, self._gone_for, rising=True)

        if self._returning:
            self._return_for += dt
            if self._return_for >= BURST_TOTAL_SECONDS or self._burst is None:
                self._clear_return()
                return out
            return self._burst.render(frame, self._return_for, rising=False)

        return out
