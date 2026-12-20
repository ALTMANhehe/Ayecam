"""Transform Into PNG effect for Ayecam (original implementation).

Goku Teleport's vanish, but instead of disappearing into thin air you
*transform into* a transparent PNG of your choice:

1. Capture a background (step out of frame, "Recapture Background").
2. Pick a transparent PNG ("Pick Transform Image") — e.g. a character.
   This image is stored separately from the shared overlay image used by
   Face Overlay / Full Overlay ("Pick Overlay Image"); changing one never
   changes the other.
3. Toggle the effect on (button or gesture binding). Your live image
   crossfades into the frozen captured background while the PNG fades /
   pops in exactly where your person silhouette was at that moment, so
   it looks like you turned into it. Toggling off plays the reverse:
   the PNG shrinks away and you fade back in.

Sizing rules (the silhouette is the bounding box of the person mask at
the moment you toggle on). The fitted PNG is then multiplied by the
``size_scale`` setting (1.0 = 100%, the default), growing/shrinking from
the anchor point so a larger value expands the PNG up/outward from where
you stand and a smaller one shrinks it in place:

* Standing (you fit fully in frame and your silhouette touches no frame
  edge, feet visible): the whole PNG is fitted *inside* the silhouette
  box, keeping its aspect ratio, bottom-aligned — it stands where you
  stood, feet on the floor line.
* Sitting/cropped (your silhouette touches any frame edge, e.g. only
  your upper body fits in frame): the PNG is scaled to your visible
  *width* and aligned vertically with the part of your body that is
  actually in frame, so it is cropped in the same proportion as you —
  e.g. if your feet are cut off at the bottom, the PNG's head lines up
  with yours and its lower body falls below the frame too, instead of
  showing the PNG's middle band. It is never squashed into your
  visible height.

Auto picks bottom when your silhouette touches no frame edge and middle
when it touches any frame edge (see ``effect_base.feet_in_frame``); the
"Anchor" dropdown under the size slider can override it (Auto / Bottom /
Middle).

Fully transparent borders around the PNG are trimmed before fitting, so
padding in your image file doesn't shrink the character. If no
background has been captured yet, the PNG is simply composited over
your live feed instead. If no PNG has been picked yet, toggling on just
vanishes you into the background (like Goku Teleport without lines).

Plugin contract (see effects/__init__.py):

    class TransformPngEffect(Effect):
        name = "transform_png"

        def apply(self, frame, background, person_mask, active, dt,
                  raw_frame=None) -> np.ndarray:
            ...
"""

import os
import cv2
import numpy as np

from effect_base import Effect, feet_in_frame, mask_alpha, person_bounds

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_IMAGE_PATH = os.path.join(HERE, "assets", "transform.png")

# Frames within this many pixels of an edge count as "cropped by camera".
EDGE_TOLERANCE_PX = 2


def _mask_alpha(mask: np.ndarray) -> np.ndarray:
    """Return the segmentation mask as float32 alpha in [0, 1]."""
    return np.clip(mask_alpha(mask), 0.0, 1.0)


def _person_bounds(alpha: np.ndarray):
    """Bounding box (x, y, w, h) of confident person pixels, or None."""
    return person_bounds(alpha)


def _trim_transparent(img: np.ndarray) -> np.ndarray:
    """Crop fully/near-transparent border rows and columns off *img*."""
    if img is None or img.ndim != 3 or img.shape[2] != 4:
        return img
    alpha = img[:, :, 3]
    rows = np.nonzero((alpha > 8).any(axis=1))[0]
    cols = np.nonzero((alpha > 8).any(axis=0))[0]
    if rows.size == 0 or cols.size == 0:
        return img
    return img[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]


def _smoothstep(t: float) -> float:
    t = min(1.0, max(0.0, t))
    return t * t * (3.0 - 2.0 * t)


class TransformPngEffect(Effect):
    name = "transform_png"

    def __init__(self):
        # Dedicated image slot — deliberately NOT named ``overlay_img`` so
        # the shared overlay picker (Face Overlay / Full Overlay) can never
        # overwrite the transform character, and vice versa.
        self.transform_img = None
        self.fade_seconds = 0.45
        self.size_scale = 1.0       # PNG size multiplier (1.0 = fit silhouette)
        self.anchor_mode = "auto"   # "auto" | "bottom" | "middle"
        self._feet = None           # last guess: "bottom" | "middle" | None
        self.anchor_status = "Anchor: no person detected"
        if os.path.exists(DEFAULT_IMAGE_PATH):
            self.transform_img = cv2.imread(DEFAULT_IMAGE_PATH, cv2.IMREAD_UNCHANGED)

        self._trimmed = None          # transform_img with transparent padding cut
        self._trimmed_source = None   # exact array the trim cache belongs to

        self._was_active = False
        self._alpha = 0.0         # 0 = fully live, 1 = fully transformed
        self._bg_snapshot = None  # frozen captured background
        self._placement = None    # (tx, ty, tw, th) PNG rect, may overflow frame
        self.manual_offset = (0.0, 0.0)  # (x, y) offset in frame pixels, applied on top of auto placement

    # -------------------------------------------------------------- sizing

    def _get_trimmed(self):
        if self._trimmed_source is not self.transform_img:
            self._trimmed = _trim_transparent(self.transform_img)
            self._trimmed_source = self.transform_img
        return self._trimmed

    def _compute_placement(self, bounds, frame_shape, img_shape, alpha=None):
        """Target rect (top-left + size) for the PNG. May extend off-frame.

        Simple rule from the silhouette's bounding box:
          * Standing — silhouette touches NO frame edge (your whole body,
            including feet, fits in frame): fit the whole PNG inside the
            silhouette, bottom-aligned on your feet.
          * Sitting/cropped — silhouette touches ANY frame edge: match
            your visible width and align the PNG with the body part that
            is actually in frame (head-aligned when your feet are cut
            off at the bottom, feet-aligned when your head is), so the
            PNG is cropped the same way you are.
        The manual Anchor override always wins over this rule.
        """
        frame_h, frame_w = frame_shape[:2]
        img_h, img_w = img_shape[:2]
        if img_h <= 0 or img_w <= 0:
            return None
        x, y, bw, bh = bounds
        center_x = x + bw / 2.0
        touches_top = y <= EDGE_TOLERANCE_PX
        touches_bottom = (y + bh) >= frame_h - EDGE_TOLERANCE_PX
        touches_left = x <= EDGE_TOLERANCE_PX
        touches_right = (x + bw) >= frame_w - EDGE_TOLERANCE_PX
        touches_frame = touches_top or touches_bottom or touches_left or touches_right

        # Resolve the anchor: manual override wins; otherwise Auto =
        # touching any frame edge means sitting, otherwise standing.
        mode = str(getattr(self, "anchor_mode", "auto") or "auto").lower()
        if mode not in ("auto", "bottom", "middle"):
            mode = "auto"
        if mode in ("bottom", "middle"):
            anchor = mode
            source = "manual"
            self._feet = mode
        else:
            guess = feet_in_frame(alpha) if alpha is not None else None
            if guess is not None:
                anchor = guess
            else:
                anchor = "middle" if touches_frame else "bottom"
            source = "auto (sitting — touches frame)" if anchor == "middle" else "auto (standing — touches no frame edge)"
            self._feet = anchor

        # Where the size_scale multiplier grows/shrinks from. "center" =
        # the placed PNG's own center; "top"/"bottom" pin resizing to the
        # uncropped edge so resizing never shifts which body part shows.
        v_anchor = "center"

        if anchor == "middle":
            # Cropped (sitting): scale to the visible width (never squashed
            # into the visible height) and align the PNG with the part of
            # your body that is actually in frame, so it is cropped the same
            # way you are instead of showing its middle band:
            #   * your feet cut off (touches bottom edge): PNG's head lines
            #     up with your head, its lower body overflows below screen;
            #   * your head cut off (touches top edge): PNG's feet line up
            #     with yours, its head overflows above screen;
            #   * cropped at both ends: PNG centered on your visible body.
            tw = float(bw)
            th = img_h * (tw / img_w)
            tx = center_x - tw / 2.0
            if touches_bottom and not touches_top:
                ty = float(y)                 # head aligned, overflow below
                v_anchor = "top"
                align = "feet cropped — PNG head aligned with yours, body overflows below"
            elif touches_top and not touches_bottom:
                ty = float(y + bh) - th       # feet aligned, overflow above
                v_anchor = "bottom"
                align = "head cropped — PNG feet aligned with yours, head overflows above"
            else:
                ty = (y + bh / 2.0) - th / 2.0  # centered on visible body
                v_anchor = "center"
                align = "cropped both ends — PNG centered on your visible body"
            self.anchor_status = (
                f"Anchor: middle ({source}) — {align}")
        else:
            # Feet in frame: fit the whole PNG inside your silhouette,
            # bottom-aligned — it stands where you stood.
            scale = min(bw / img_w, bh / img_h)
            tw = img_w * scale
            th = img_h * scale
            tx = center_x - tw / 2.0
            ty = float(y + bh) - th  # bottom-aligned: feet on the floor line
            self.anchor_status = (
                f"Anchor: bottom ({source}) — PNG will stand on your feet")

        # User size multiplier, expanding from the anchor point: bottom-
        # anchored PNGs grow/shrink from your feet line; middle-anchored
        # PNGs grow/shrink from the uncropped body edge (head or feet), or
        # from the visible-body center when cropped at both ends.
        try:
            factor = float(self.size_scale)
        except (TypeError, ValueError):
            factor = 1.0
        if factor != 1.0:
            factor = max(0.05, min(4.0, factor))
            if anchor == "middle":
                anchor_y = ty + th if v_anchor == "bottom" else ty
                if v_anchor == "center":
                    anchor_y = ty + th / 2.0
                tw *= factor
                th *= factor
                tx = center_x - tw / 2.0
                if v_anchor == "bottom":
                    ty = anchor_y - th
                elif v_anchor == "top":
                    ty = anchor_y
                else:
                    ty = anchor_y - th / 2.0
            else:
                anchor_y = ty + th  # floor / feet line
                tw *= factor
                th *= factor
                tx = center_x - tw / 2.0
                ty = anchor_y - th
        # Apply the manual drag offset on top of the auto placement.
        tx += self.manual_offset[0]
        ty += self.manual_offset[1]
        return (tx, ty, tw, th)

    def _probe_anchor(self, person_mask, frame_shape):
        """Update the live anchor indicator (``anchor_status``) cheaply.

        Runs every frame so the UI can show, before you even toggle,
        which anchor Auto would pick: standing (silhouette touches no
        frame edge) -> bottom; sitting (silhouette touches any frame
        edge) -> middle. Respects the manual override.
        """
        mode = str(getattr(self, "anchor_mode", "auto") or "auto").lower()
        if mode not in ("auto", "bottom", "middle"):
            mode = "auto"
        if mode in ("bottom", "middle"):
            self._feet = mode
            self.anchor_status = f"Anchor: {mode} (manual override)"
            return
        if person_mask is None:
            self.anchor_status = "Anchor: no person detected"
            return
        alpha = _mask_alpha(person_mask)
        guess = feet_in_frame(alpha)
        if guess == "middle":
            self._feet = "middle"
            self.anchor_status = (
                "Anchor: middle (auto · sitting — your silhouette touches "
                "a frame edge) — PNG aligned with your visible body, "
                "cropped like you")
        elif guess == "bottom":
            self._feet = "bottom"
            self.anchor_status = (
                "Anchor: bottom (auto · standing — your silhouette touches "
                "no frame edge, feet visible) — PNG will stand on your feet")
        else:
            self.anchor_status = "Anchor: no person detected"

    def set_manual_offset(self, x: float, y: float):
        """Set a manual (x, y) offset in frame pixels applied on top of the
        auto-computed placement, so you can drag the PNG wherever you want.
        """
        try:
            self.manual_offset = (float(x), float(y))
        except (TypeError, ValueError):
            self.manual_offset = (0.0, 0.0)

    def _capture(self, frame, background, person_mask):
        """Freeze the backdrop and placement for this transformation."""
        if background is not None and self._bg_snapshot is None:
            self._bg_snapshot = background.copy()
        img = self._get_trimmed() if self.transform_img is not None else None
        if img is not None and self._placement is None and person_mask is not None:
            alpha = _mask_alpha(person_mask)
            bounds = _person_bounds(alpha)
            if bounds:
                self._placement = self._compute_placement(
                    bounds, frame.shape, img.shape, alpha=alpha)

    def _clear(self):
        self._bg_snapshot = None
        self._placement = None

    # -------------------------------------------------------------- drawing

    def _paste_png(self, base, img, placement, alpha):
        """Composite *img* onto *base* at *placement* with a pop-in scale."""
        tx, ty, tw, th = placement
        frame_h, frame_w = base.shape[:2]

        # Slight overshoot settle: starts at 92% size, grows to 100%.
        size = 0.92 + 0.08 * _smoothstep(alpha)
        cur_w = max(1, int(round(tw * size)))
        cur_h = max(1, int(round(th * size)))
        center_x = tx + tw / 2.0
        center_y = ty + th / 2.0
        cur_x = int(round(center_x - cur_w / 2.0))
        cur_y = int(round(center_y - cur_h / 2.0))

        resized = cv2.resize(img, (cur_w, cur_h), interpolation=cv2.INTER_AREA)

        # Clip to the frame — overflow (the cropped-body case) is cut off.
        x0, y0 = max(0, cur_x), max(0, cur_y)
        x1, y1 = min(frame_w, cur_x + cur_w), min(frame_h, cur_y + cur_h)
        if x1 <= x0 or y1 <= y0:
            return base
        src_x0, src_y0 = x0 - cur_x, y0 - cur_y
        src = resized[src_y0:src_y0 + (y1 - y0), src_x0:src_x0 + (x1 - x0)]
        if src.shape[2] == 4:
            a = (src[:, :, 3].astype(np.float32) / 255.0) * alpha
            a = np.stack([a] * 3, axis=-1)
            patch = src[:, :, :3].astype(np.float32)
        else:
            a = np.full(src.shape[:2] + (1,), alpha, dtype=np.float32)
            a = np.repeat(a, 3, axis=2)
            patch = src[:, :, :3].astype(np.float32)
        roi = base[y0:y1, x0:x1].astype(np.float32)
        base[y0:y1, x0:x1] = (patch * a + roi * (1.0 - a)).astype(np.uint8)
        return base

    # -------------------------------------------------------------- contract

    def apply(self, frame, background, person_mask, active, dt, raw_frame=None):
        # Refresh the live anchor indicator even while idle, so the UI
        # shows bottom/middle before the effect is toggled.
        try:
            self._probe_anchor(person_mask, frame.shape)
        except Exception:
            pass

        # Rising edge: freeze backdrop + silhouette placement once.
        if active and not self._was_active:
            self._clear()
            self._capture(frame, background, person_mask)
        self._was_active = active

        # Lazily capture if we toggled on before mask/background existed.
        if active:
            img = self._get_trimmed() if self.transform_img is not None else None
            if self._bg_snapshot is None or (img is not None and self._placement is None):
                self._capture(frame, background, person_mask)

        # Advance the transform amount (drives both fades).
        step_dt = float(dt) if dt else 0.016
        if self.fade_seconds and self.fade_seconds > 0:
            step = step_dt / float(self.fade_seconds)
        else:
            step = 1.0
        if active:
            self._alpha = min(1.0, self._alpha + step)
        else:
            self._alpha = max(0.0, self._alpha - step)

        if self._alpha <= 0.0:
            self._clear()
            return frame.copy()

        # Base image: crossfade live feed <-> frozen background. Without a
        # captured background there is nothing to crossfade to, so the PNG
        # is composited over the live feed.
        if self._bg_snapshot is not None:
            snap = self._bg_snapshot
            if snap.shape[:2] != frame.shape[:2]:
                snap = cv2.resize(snap, (frame.shape[1], frame.shape[0]),
                                  interpolation=cv2.INTER_AREA)
            a = self._alpha
            base = (snap.astype(np.float32) * a +
                    frame.astype(np.float32) * (1.0 - a)).astype(np.uint8)
        else:
            base = frame.copy()

        img = self._get_trimmed() if self.transform_img is not None else None
        if img is not None and self._placement is not None:
            base = self._paste_png(base, img, self._placement, self._alpha)
        return base
