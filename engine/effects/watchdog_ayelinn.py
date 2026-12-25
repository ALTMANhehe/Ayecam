"""Watchdog-Ayelinn(WIP) vanish effect for Ayecam.

While held, thick gray stippled rings are emitted from the center of the
screen and travel outward over a frozen copy of the captured background.
Emission stops halfway through ``show_seconds`` (default 2s); the last ring
then travels out of frame and only the clean background picture remains.
Releasing the effect cuts cleanly back to the live frame (no fade).

Plugin contract (see engine/effects/base.py)::

    class WatchdogAyelinnEffect(Effect):
        name = "watchdog-Ayelinn(WIP)"

        def apply(self, frame, background, person_mask, active, dt,
                  raw_frame=None) -> np.ndarray:
            ...
"""

import time

import cv2
import numpy as np

from engine.effects.base import Effect, mask_alpha, person_bounds


def _seed_from_bounds(bounds):
    """Deterministic per-trigger seed so repeat triggers look coherent."""
    if bounds is None:
        return 9137
    x, y, bw, bh = bounds
    seed = (x * 73856093) ^ (y * 19349663) ^ (bw * 83492791) ^ (bh * 2971215073)
    return int(seed & 0xFFFFFFFF)


def _make_bayer_4():
    """4x4 Bayer threshold matrix normalized to [0, 1)."""
    base = np.array(
        [
            [0, 8, 2, 10],
            [12, 4, 14, 6],
            [3, 11, 1, 9],
            [15, 7, 13, 5],
        ],
        dtype=np.float32,
    )
    return (base + 0.5) / 16.0


class WatchdogAyelinnEffect(Effect):
    name = "watchdog-Ayelinn(WIP)"

    def __init__(self):
        # Adjustable parameters (plain attributes; no per-effect settings UI
        # exists in settings_store.py yet).
        self.intensity = 0.92          # dither fill density (0..1.5)
        self.ring_spacing = 64.0       # distance between ring centers (px)
        self.ring_duty = 0.38          # base gray band fraction; black gap is thicker
        self.outer_thicken = 0.70      # extra band width gained toward the edges
        self.dither_scale = 3          # Bayer cell size in pixels (1, 2, 3, 4, ...)
        self.gray_level = 0.62         # ring brightness cap (gray, not white)
        self.distortion = 1.0          # radial/angular warp strength (0 = clean circles)
        self.glitch_amount = 0.16      # restrained vertical tear strength (0..1)
        self.scanline_jitter = 2       # max horizontal jitter (px)
        self.show_seconds = 3.0        # click -> last ring exits frame
        self.invert_colors = False
        self.opacity = 0.88            # blend amount when no background snapshot

        # Vanish state.
        self._frozen = None            # backdrop snapshot held while vanished
        self._was_active = False
        self._gone_for = 0.0           # seconds since the trigger
        self._seed = 9137

        # Cached render buffers, rebuilt on resolution/parameter change.
        self._size = None
        self._radius_half = None
        self._center_mask = None
        self._bayer_threshold = None
        self._sin3 = None
        self._cos3 = None
        self._sin7 = None
        self._cos7 = None
        self._sin_r = None
        self._cos_r = None
        self._noise = None
        self._ring_spacing = None
        self._dither_scale = None
        self._t0 = time.perf_counter()

    def _ensure_buffers(self, h, w):
        dscale = max(1, int(self.dither_scale))
        spacing = max(8.0, float(self.ring_spacing))
        if (
            self._size == (h, w)
            and self._bayer_threshold is not None
            and self._dither_scale == dscale
            and self._ring_spacing == spacing
        ):
            return

        self._size = (h, w)
        self._dither_scale = dscale
        self._ring_spacing = spacing

        cy = (h - 1) * 0.5
        cx = (w - 1) * 0.5
        yy, xx = np.indices((h, w), dtype=np.float32)
        dx = xx - cx
        dy = yy - cy

        # Smooth ring fields (warp, band level, shell) are computed at half
        # resolution and upscaled; the Bayer dither threshold stays full-res
        # so the stippling remains crisp.
        hh, hw = (h + 1) // 2, (w + 1) // 2
        yy2, xx2 = np.indices((hh, hw), dtype=np.float32)
        dx2 = xx2 * 2.0 - cx
        dy2 = yy2 * 2.0 - cy
        radius2 = np.sqrt(dx2 * dx2 + dy2 * dy2).astype(np.float32)
        self._radius_half = radius2

        angle2 = np.arctan2(dy2, dx2).astype(np.float32)
        self._sin3 = np.sin(3.0 * angle2).astype(np.float32)
        self._cos3 = np.cos(3.0 * angle2).astype(np.float32)
        self._sin7 = np.sin(7.0 * angle2).astype(np.float32)
        self._cos7 = np.cos(7.0 * angle2).astype(np.float32)
        radial_phase2 = (radius2 * 0.018).astype(np.float32)
        self._sin_r = np.sin(radial_phase2).astype(np.float32)
        self._cos_r = np.cos(radial_phase2).astype(np.float32)

        gh, gw = max(3, h // 40), max(3, w // 40)
        coarse = np.random.default_rng(4242).random((gh, gw)).astype(np.float32)
        self._noise = cv2.resize(coarse, (hw, hh), interpolation=cv2.INTER_LINEAR)

        # Slightly quieter inner core so the center keeps breathing room.
        norm_r = np.clip(np.sqrt(dx * dx + dy * dy) / (max(h, w) * 0.52), 0.0, 1.0)
        self._center_mask = np.ascontiguousarray(
            (0.45 + 0.55 * (norm_r ** 1.25)).astype(np.float32)
        )

        bayer = _make_bayer_4()
        if dscale != 1:
            bayer = np.repeat(np.repeat(bayer, dscale, axis=0), dscale, axis=1)
        bh, bw = bayer.shape
        reps_y = (h + bh - 1) // bh
        reps_x = (w + bw - 1) // bw
        tiled = np.tile(bayer, (reps_y, reps_x))[:h, :w]
        self._bayer_threshold = np.ascontiguousarray(tiled * 0.82 + 0.09, dtype=np.float32)

    def _render_rings(self, h, w, t, inner, outer):
        """Render outward-moving gray stippled rings inside [inner, outer].

        ``inner`` is the radius of the last ring emitted from the center
        (grows once emission stops); ``outer`` is the leading wavefront.
        """
        self._ensure_buffers(h, w)
        radius = self._radius_half
        bayer_threshold = self._bayer_threshold
        hh, hw = radius.shape

        spacing = max(8.0, float(self.ring_spacing))
        duty = float(np.clip(self.ring_duty, 0.15, 0.75))
        dist_amt = float(np.clip(self.distortion, 0.0, 2.0))

        # Warp radius with slow angular + radial waves so rings are irregular
        # instead of solid, unified concentric circles.
        a3, a7, ar = t * 0.8, -t * 1.1, t * 1.7
        warp = (
            9.0 * (self._sin3 * np.cos(a3) + self._cos3 * np.sin(a3))
            + 5.0 * (self._sin7 * np.cos(a7) + self._cos7 * np.sin(a7))
            + 7.0 * (self._sin_r * np.cos(ar) + self._cos_r * np.sin(ar))
        ).astype(np.float32) * dist_amt

        # Bands get thicker the farther out they go, while black gaps stay
        # wider than the gray bands. Slowly drifting noise also varies width
        # and erodes patches so the rings look distressed, not uniform.
        max_r = max(1.0, float(np.hypot(w * 0.5, h * 0.5)))
        r_norm = np.clip(radius / max_r, 0.0, 1.0)
        growth = 0.55 + float(np.clip(self.outer_thicken, 0.0, 1.5)) * r_norm
        noise = np.roll(self._noise, int(t * 8.0) % hw, axis=1)
        local_duty = np.clip(
            duty * growth * (0.80 + 0.40 * noise), 0.14, 0.48
        ).astype(np.float32)
        half = local_duty * 0.5
        edge = np.maximum(0.02, local_duty * 0.16)
        gate = np.clip((noise - 0.10) * 1.6, 0.45, 1.0).astype(np.float32)

        # Ring phase anchored to ``outer`` (the leading wavefront), so every
        # band translates outward at the wavefront speed instead of staying
        # in place while new rings appear behind it.
        frac = ((outer - (radius + warp)) / spacing) % 1.0
        band_dist = np.abs(frac - half)
        band = np.clip((half - band_dist) / edge, 0.0, 1.0).astype(np.float32)
        level_half = np.clip(band * float(self.intensity) * gate, 0.0, 1.0)
        level = cv2.resize(level_half, (w, h), interpolation=cv2.INTER_LINEAR)
        dots = (level > bayer_threshold).astype(np.float32)

        gain = float(self.gray_level)
        center_gain = np.clip(self._center_mask * gain, 0.15, gain)
        gray = 0.02 + dots * center_gain

        if self.invert_colors:
            gray = 1.0 - gray

        # Only the expanding shell of emitted rings is visible; outside the
        # wavefront and inside the last ring the background shows untouched.
        shell_half = np.clip((outer + duty * 0.5 * spacing - radius) / (spacing * 0.45), 0.0, 1.0)
        shell_half *= np.clip((radius - inner) / (spacing * 0.35), 0.0, 1.0)
        shell = cv2.resize(shell_half.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
        gray *= shell

        gray_u8 = np.clip(gray * 255.0, 0, 255).astype(np.uint8)
        fx = cv2.merge([gray_u8, gray_u8, gray_u8])

        # Restrained glitch tears, confined to the shell.
        amount = float(np.clip(self.glitch_amount, 0.0, 1.0))
        if amount > 0.0:
            fx = self._apply_glitch(fx, t, amount)
            # Re-mask any tear streaks that spilled outside the shell.
            fx = (fx.astype(np.float32) * shell[:, :, None]
                  + np.zeros_like(fx, dtype=np.float32) * (1.0 - shell[:, :, None]))
            fx = np.clip(fx, 0, 255).astype(np.uint8)
        return fx, shell

    def _apply_glitch(self, img, t, amount):
        """Add restrained vertical tear streaks, dropouts, and scanline jitter."""
        h, w = img.shape[:2]
        out = img.copy()

        step = int(t * 18.0)
        rng = np.random.default_rng(step + self._seed)

        max_jitter = max(0, int(self.scanline_jitter))
        if max_jitter > 0:
            band_count = max(1, int(2 + amount * 5))
            for _ in range(band_count):
                band_h = int(rng.integers(2, max(4, h // 20)))
                y0 = int(rng.integers(0, max(1, h - band_h)))
                dx = int(rng.integers(-max_jitter, max_jitter + 1))
                if dx != 0:
                    out[y0:y0 + band_h] = np.roll(out[y0:y0 + band_h], dx, axis=1)

        streak_count = max(2, int(4 + amount * 16))
        xs = rng.integers(0, w, size=streak_count)
        widths = rng.integers(1, max(2, int(1 + amount * 4)), size=streak_count)
        kinds = rng.random(streak_count)

        for x0, sw, kind in zip(xs, widths, kinds):
            x0, x1 = int(x0), min(w, int(x0 + sw))
            if x1 <= x0:
                continue
            col = out[:, x0:x1]
            if kind < 0.10 * amount:
                seg_lo = min(h, max(12, h // 6))
                seg_h = int(rng.integers(seg_lo, h + 1))
                y0 = 0 if seg_h >= h else int(rng.integers(0, h - seg_h))
                out[y0:y0 + seg_h, x0:x1] = 0
            elif kind < 0.45:
                shift = int(rng.integers(-14, 15))
                shifted = np.roll(col, shift, axis=0)
                spike = np.clip(
                    shifted.astype(np.int16) + int(60 + 90 * amount), 0, 255
                ).astype(np.uint8)
                out[:, x0:x1] = spike
            else:
                boost = int(18 + 65 * amount)
                out[:, x0:x1] = np.clip(
                    col.astype(np.int16) + boost, 0, 255
                ).astype(np.uint8)

        if rng.random() < (0.12 + 0.22 * amount):
            y = int(rng.integers(0, h))
            hline = max(1, int(rng.integers(1, 3)))
            y1 = min(h, y + hline)
            dx = int(rng.integers(-14, 15))
            out[y:y1] = np.roll(out[y:y1], dx, axis=1)
            out[y:y1] = 225

        return out

    def apply(self, frame, background, person_mask, active, dt, raw_frame=None):
        if frame is None:
            return frame
        h, w = frame.shape[:2]
        if h <= 0 or w <= 0:
            return frame

        step_dt = float(dt) if dt else 0.016
        alpha = mask_alpha(person_mask)

        # Rising edge: freeze the empty room and seed the ripple train.
        if active and not self._was_active:
            self._gone_for = 0.0
            bounds = person_bounds(alpha) if alpha is not None else None
            self._seed = _seed_from_bounds(bounds)
            self._frozen = background.copy() if background is not None else None

        # Release: clean cut back to the live frame (no fade-out).
        elif not active and self._was_active:
            self._frozen = None
            self._gone_for = 0.0

        self._was_active = active

        if not active:
            return frame

        base = self._frozen
        if base is None:
            base = frame
            max_opacity = float(np.clip(self.opacity, 0.0, 1.0))
        else:
            if base.shape[:2] != (h, w):
                base = cv2.resize(base, (w, h), interpolation=cv2.INTER_AREA)
            max_opacity = 1.0

        self._gone_for += step_dt
        spacing = max(8.0, float(self.ring_spacing))
        total = max(0.2, float(self.show_seconds))
        max_r = float(np.hypot(w * 0.5, h * 0.5)) + spacing
        # Wavefront reaches the farthest corner halfway through; the last
        # ring emitted at that moment then travels out of frame by ``total``.
        speed = 2.0 * max_r / total
        emit_seconds = total * 0.5
        outer = speed * self._gone_for
        inner = speed * max(0.0, self._gone_for - emit_seconds)

        if inner >= max_r:
            # Last ring has left the frame: only the background picture.
            out = base.copy()
        else:
            t = time.perf_counter() - self._t0
            fx, shell = self._render_rings(h, w, t, inner, outer)
            blend = (shell * max_opacity)[:, :, None].astype(np.float32)
            out = (fx.astype(np.float32) * blend
                   + base.astype(np.float32) * (1.0 - blend))
            out = np.clip(out, 0, 255).astype(np.uint8)

        # Contract: contiguous BGR uint8, exact same (H, W, 3) shape.
        if out.shape != frame.shape:
            out = cv2.resize(out, (w, h), interpolation=cv2.INTER_LINEAR)
        if out.dtype != np.uint8:
            out = np.clip(out, 0, 255).astype(np.uint8)
        if not out.flags["C_CONTIGUOUS"]:
            out = np.ascontiguousarray(out)
        return out
