"""Glitch Teleport effect for Ayecam (original implementation).

Same hold-to-trigger semantics as the Goku Teleport effect: while active the
live person is replaced by a frozen copy of the captured background, and a
burst of digital glitch plays over that frozen frame. Instead of speed lines
the burst is made of RGB channel splits, horizontal band tears, displaced
blocks and whole-frame shifts. It holds briefly, then fades out while the
person stays gone. When the effect turns off, the same burst is replayed over
the live frame in reverse, so reappearing reads as the reverse of glitching
out.

The effect is fully procedural: no assets, no models and no persistent state
beyond the current burst layout.

Plugin contract (see effects/__init__.py):

    class GlitchEffect(Effect):
        name = "glitch"

        def apply(self, frame, background, person_mask, active, dt,
                  raw_frame=None) -> np.ndarray:
            ...
"""

import cv2
import numpy as np

from engine.effects.base import Effect, mask_alpha, person_bounds

# Burst timing (seconds). The glitch holds at full strength briefly, then
# eases out with a squared falloff.
BURST_HOLD_SECONDS = 0.28
BURST_FADE_SECONDS = 0.24
BURST_TOTAL_SECONDS = BURST_HOLD_SECONDS + BURST_FADE_SECONDS

# How often the glitch pattern is re-rolled, in steps per second. Fast enough
# to read as digital corruption, slow enough to stay coherent between steps.
GLITCH_RATE = 30.0

# Seed mixing constant for the per-step pattern.
_MIX = 0x9E3779B1


def _burst_strength(elapsed: float) -> float:
    """Opacity envelope: full during the hold, squared fade afterwards."""
    if elapsed <= BURST_HOLD_SECONDS:
        return 1.0
    progress = (elapsed - BURST_HOLD_SECONDS) / BURST_FADE_SECONDS
    progress = min(1.0, max(0.0, progress))
    return (1.0 - progress) ** 2


def _shift(img: np.ndarray, dy: int, dx: int) -> np.ndarray:
    """Copy ``img`` shifted by (dy, dx); vacated pixels stay black."""
    h, w = img.shape[:2]
    out = np.zeros_like(img)
    ys0, ys1 = max(0, dy), min(h, h + dy)
    xs0, xs1 = max(0, dx), min(w, w + dx)
    sy0, sy1 = max(0, -dy), min(h, h - dy)
    sx0, sx1 = max(0, -dx), min(w, w - dx)
    if ys1 > ys0 and xs1 > xs0:
        out[ys0:ys1, xs0:xs1] = img[sy0:sy1, sx0:sx1]
    return out


def _chroma_split(base: np.ndarray, dx_r: int, dy_r: int,
                  dx_b: int, dy_b: int) -> np.ndarray:
    """Split red and blue away from green by shifting each channel."""
    b, g, r = cv2.split(base)
    b = _shift(b, dy_b, dx_b)
    r = _shift(r, dy_r, dx_r)
    return cv2.merge([b, g, r])


def _tear_band(layer: np.ndarray, base: np.ndarray, y: int, h: int,
               dx: int) -> None:
    """Roll a horizontal band sideways inside ``layer`` using source rows."""
    h_img, w_img = layer.shape[:2]
    y0 = max(0, y)
    y1 = min(h_img, y + h)
    if y1 <= y0:
        return
    band = base[y0:y1].copy()
    if dx:
        band = np.roll(band, dx, axis=1)
    layer[y0:y1] = band


def _copy_block(dst: np.ndarray, src: np.ndarray, x: int, y: int, w: int,
                h: int, sx: int, sy: int) -> None:
    """Copy a rectangle from ``src`` to ``dst`` at an offset location."""
    h_img, w_img = dst.shape[:2]
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(w_img, x + w), min(h_img, y + h)
    if x1 <= x0 or y1 <= y0:
        return
    sx0 = max(0, sx + (x0 - x))
    sy0 = max(0, sy + (y0 - y))
    sx1 = min(w_img, sx + (x1 - x))
    sy1 = min(h_img, sy + (y1 - y))
    if sx1 <= sx0 or sy1 <= sy0:
        return
    dst[y0:y1, x0:x1] = src[sy0:sy1, sx0:sx1]


class _GlitchBurst:
    """A fixed layout of glitch ops re-rolled every step while it plays."""

    def __init__(self, bounds, frame_shape):
        x, y, w, h = bounds
        frame_h, frame_w = frame_shape[:2]

        # Deterministic per-trigger layout, seeded from the silhouette so
        # repeat triggers in the same spot look similar frame to frame.
        seed = (x * 73856093) ^ (y * 19349663) ^ (w * 83492791) ^ (h * 2971215073)
        self.seed = seed & 0xFFFFFFFF
        rng = np.random.default_rng(self.seed)

        def _int(lo: int, hi: int) -> int:
            return int(rng.integers(lo, hi + 1))

        # Horizontal band positions used by the tear op.
        self.bands = []
        for _ in range(_int(3, 6)):
            band_h = _int(6, max(7, frame_h // 10))
            band_y = _int(0, max(0, frame_h - band_h))
            self.bands.append((band_y, band_h))

        # Rectangles that get copied from elsewhere in the frozen frame.
        self.blocks = []
        for _ in range(_int(3, 6)):
            bw = _int(16, max(17, frame_w // 4))
            bh = _int(8, max(9, frame_h // 8))
            bx = _int(0, max(0, frame_w - bw))
            by = _int(0, max(0, frame_h - bh))
            sx = _int(0, max(0, frame_w - bw))
            sy = _int(0, max(0, frame_h - bh))
            self.blocks.append((bx, by, bw, bh, sx, sy))

        # Red/blue channel split offsets.
        self.chroma = [
            (_int(-120, 120), _int(-60, 60), _int(-120, 120), _int(-60, 60))
            for _ in range(_int(2, 4))
        ]

    def render(self, base: np.ndarray, elapsed: float, rising: bool) -> np.ndarray:
        """Composite the glitch burst over ``base``.

        ``rising`` selects the play direction: forward while the person
        vanishes and reverse while they return.
        """
        strength = _burst_strength(elapsed)
        if strength <= 0.0:
            return base.copy()

        # Re-roll the pattern at a fixed rate so the corruption keeps
        # moving, but each step stays coherent for a few frames.
        phase = elapsed if rising else max(0.0, BURST_TOTAL_SECONDS - elapsed)
        step = int(phase * GLITCH_RATE)
        rng = np.random.default_rng((self.seed ^ (step * _MIX)) & 0xFFFFFFFF)

        layer = base.copy()

        # Chromatic aberration: red and blue shifted away from green.
        if self.chroma and rng.random() < 0.85:
            dx_r, dy_r, dx_b, dy_b = self.chroma[int(rng.integers(len(self.chroma)))]
            if not rising:
                dx_r, dx_b = -dx_r, -dx_b
            layer = _chroma_split(layer, dx_r, dy_r, dx_b, dy_b)

        # Horizontal band tears: roll strips of the frame sideways.
        for _ in range(int(rng.integers(1, 4))):
            if not self.bands:
                break
            band_y, band_h = self.bands[int(rng.integers(len(self.bands)))]
            dx = int(rng.integers(-180, 181))
            if not rising:
                dx = -dx
            _tear_band(layer, base, band_y, band_h, dx)

        # Displaced blocks: copy rectangles from elsewhere in the frame.
        for _ in range(int(rng.integers(0, 3))):
            if not self.blocks:
                break
            bx, by, bw, bh, sx, sy = self.blocks[int(rng.integers(len(self.blocks)))]
            _copy_block(layer, base, bx, by, bw, bh, sx, sy)

        # Occasional full-frame shift for a hard digital jump.
        if rng.random() < 0.25:
            dy = int(rng.integers(-40, 41))
            dx = int(rng.integers(-120, 121))
            if not rising:
                dy, dx = -dy, -dx
            layer = _shift(layer, dy, dx)

        # Fade the whole corruption back to the clean frame.
        return cv2.addWeighted(layer, strength, base, 1.0 - strength, 0)


class GlitchEffect(Effect):
    name = "glitch"

    def __init__(self):
        self._frozen = None        # backdrop snapshot held while vanished
        self._burst = None         # glitch layout for the current trigger
        self._was_active = False
        self._gone_for = 0.0       # seconds since the trigger cut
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
            bounds = person_bounds(mask_alpha(person_mask))
            self._burst = _GlitchBurst(bounds, frame.shape) if bounds else None
            self._frozen = background.copy()

        # Falling edge: hand the same layout to the return burst.
        elif not active and self._was_active:
            if self._frozen is not None:
                if self._burst is None:
                    bounds = person_bounds(mask_alpha(person_mask))
                    if bounds:
                        self._burst = _GlitchBurst(bounds, frame.shape)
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