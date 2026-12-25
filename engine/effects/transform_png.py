"""Add PNG effect for Ayecam.

Lets you add one or more transparent PNGs that are placed on your person
silhouette (like the old Transform PNG effect), with per-PNG size, anchor,
and manual position offset. Multiple PNGs can be active at the same time and
repositioned independently on the preview.

Behavior (per PNG):
- On activation, the PNG is placed relative to the person silhouette bounds.
- Standing (silhouette touches no frame edge): fit whole PNG inside silhouette,
  bottom-aligned.
- Sitting/cropped (touches frame edge): match visible width and align to the
  visible body part so cropping matches.
- Manual anchor override (auto/bottom/middle) and manual X/Y offset are supported.

Plugin contract:
    class AddPngEffect(Effect):
        name = "add_png"
        def apply(self, frame, background, person_mask, active, dt, raw_frame=None)
"""

import os
import threading
import uuid

import cv2
import numpy as np

from engine.effects.base import Effect, feet_in_frame, mask_alpha, person_bounds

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


def _new_png_item(path=None, img=None):
    return {
        "id": uuid.uuid4().hex[:10],
        "path": path,
        "img": img,
        "trimmed": _trim_transparent(img) if img is not None else None,
        "trimmed_source": img,
        "size_scale": 1.0,      # 1.0 = 100%
        "anchor_mode": "auto",  # auto|bottom|middle|none
        "manual_offset": (0.0, 0.0),
        "placement": None,      # (tx, ty, tw, th) in frame coords
        "alpha": 0.0,
        "was_active": False,
        "bg_snapshot": None,
        "anchor_status": "Anchor: no person detected",
        "_feet": None,
    }


class AddPngEffect(Effect):
    name = "add_png"

    def __init__(self):
        self.fade_seconds = 0.45
        self._lock = threading.RLock()
        self.pngs = []  # list of PNG item dicts
        self.anchor_status = "Anchor: no person detected"  # summary / last
        # Backward-compat single-image fields (used by older code paths; kept in sync with first item)
        self.transform_img = None
        self.size_scale = 1.0
        self.anchor_mode = "auto"
        self.manual_offset = (0.0, 0.0)
        self._placement = None

        # Do not auto-load default asset into multi-list (avoids surprise). Keep compat only.
        if os.path.exists(DEFAULT_IMAGE_PATH):
            img = cv2.imread(DEFAULT_IMAGE_PATH, cv2.IMREAD_UNCHANGED)
            if img is not None:
                self.transform_img = img

    # -------------------------------------------------------------- item mgmt
    def _sync_compat_from_first(self):
        with self._lock:
            self._sync_compat_from_first_locked()

    def _sync_compat_from_first_locked(self):
        item = self.pngs[0] if self.pngs else None
        if item is None:
            self.transform_img = None
            self._placement = None
            self.manual_offset = (0.0, 0.0)
            self.size_scale = 1.0
            self.anchor_mode = "auto"
            return
        self.transform_img = item.get("img")
        self._placement = item.get("placement")
        self.manual_offset = tuple(item.get("manual_offset", (0.0, 0.0)))
        self.size_scale = float(item.get("size_scale", 1.0))
        self.anchor_mode = str(item.get("anchor_mode", "auto"))

    def add_png(self, path, img=None):
        if img is None:
            img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        if img is None:
            return None
        item = _new_png_item(path=path, img=img)
        with self._lock:
            self.pngs.append(item)
            self._sync_compat_from_first_locked()
        return item["id"]

    def remove_png(self, item_id):
        with self._lock:
            before = len(self.pngs)
            self.pngs = [p for p in self.pngs if p.get("id") != item_id]
            if len(self.pngs) != before:
                self._sync_compat_from_first_locked()
                return True
        return False

    def get_png(self, item_id):
        for p in self.pngs:
            if p.get("id") == item_id:
                return p
        return None

    def clear_pngs(self):
        with self._lock:
            self.pngs = []
            self._sync_compat_from_first_locked()

    def snapshot(self):
        """Return a shallow copy of the PNG item list for safe cross-thread reads."""
        with self._lock:
            return list(self.pngs)

    def set_manual_offset(self, x: float, y: float, item_id=None):
        """Set manual offset for one PNG (or first for backward compat)."""
        try:
            off = (float(x), float(y))
        except (TypeError, ValueError):
            off = (0.0, 0.0)
        with self._lock:
            item = self.get_png(item_id) if item_id else (self.pngs[0] if self.pngs else None)
            if item is None:
                self.manual_offset = off
                return
            old = item.get("manual_offset", (0.0, 0.0))
            try:
                old = (float(old[0]), float(old[1]))
            except Exception:
                old = (0.0, 0.0)
            dx, dy = off[0] - old[0], off[1] - old[1]
            item["manual_offset"] = off
            p = item.get("placement")
            if p and len(p) == 4 and (dx != 0.0 or dy != 0.0):
                # Move current placement directly to avoid recompute flicker.
                item["placement"] = (float(p[0]) + dx, float(p[1]) + dy, float(p[2]), float(p[3]))
            self._sync_compat_from_first_locked()

    def set_size_scale(self, scale, item_id=None):
        with self._lock:
            item = self.get_png(item_id) if item_id else (self.pngs[0] if self.pngs else None)
            if item is None:
                return
            try:
                item["size_scale"] = max(0.10, min(3.0, float(scale)))
            except (TypeError, ValueError):
                return
            item["placement"] = None
            self._sync_compat_from_first_locked()

    def set_size_and_offset(self, scale, x, y, item_id=None, placement=None):
        """Atomically update scale + manual offset to avoid drag/resize flicker."""
        with self._lock:
            item = self.get_png(item_id) if item_id else (self.pngs[0] if self.pngs else None)
            if item is None:
                return
            try:
                item["size_scale"] = max(0.10, min(3.0, float(scale)))
            except (TypeError, ValueError):
                pass
            try:
                item["manual_offset"] = (float(x), float(y))
            except (TypeError, ValueError):
                pass
            if placement is not None and len(placement) == 4:
                item["placement"] = tuple(float(v) for v in placement)
            else:
                mode = str(item.get("anchor_mode", "auto") or "auto").lower()
                if mode == "none":
                    img = self.get_trimmed(item)
                    if img is not None:
                        # Recompute from the known none-anchor formula (no person mask needed).
                        item["placement"] = self._compute_placement(item, None, (1, 1), img.shape, alpha=None)
                else:
                    # Keep current placement during interactive drag; worker will
                    # recompute on next normal capture/anchor change.
                    pass
            self._sync_compat_from_first_locked()

    def set_anchor_mode(self, mode, item_id=None):
        mode = str(mode or "auto").lower()
        if mode not in ("auto", "bottom", "middle", "none"):
            mode = "auto"
        with self._lock:
            item = self.get_png(item_id) if item_id else (self.pngs[0] if self.pngs else None)
            if item is None:
                return
            item["anchor_mode"] = mode
            item["placement"] = None
            self._sync_compat_from_first_locked()

    def get_trimmed(self, item):
        img = item.get("img")
        if item.get("trimmed_source") is not img:
            item["trimmed"] = _trim_transparent(img)
            item["trimmed_source"] = img
        return item.get("trimmed")

    # -------------------------------------------------------------- sizing
    def _compute_placement(self, item, bounds, frame_shape, img_shape, alpha=None):
        """Target rect (top-left + size) for the PNG. May extend off-frame."""
        frame_h, frame_w = frame_shape[:2]
        img_h, img_w = img_shape[:2]
        if img_h <= 0 or img_w <= 0:
            return None
        mode = str(item.get("anchor_mode", "auto") or "auto").lower()
        if mode not in ("auto", "bottom", "middle", "none"):
            mode = "auto"

        if mode == "none":
            # Anchor disabled: fixed frame-centered placement, scaled by
            # size_scale and shifted only by manual_offset. Never follows the
            # detected person / silhouette bounds.
            factor = 1.0
            try:
                factor = max(0.10, min(3.0, float(item.get("size_scale", 1.0))))
            except (TypeError, ValueError):
                pass
            fit = min(frame_h / float(img_h), frame_w / float(img_w))
            tw = img_w * fit * factor
            th = img_h * fit * factor
            center_x, center_y = frame_w / 2.0, frame_h / 2.0
            tx, ty = center_x - tw / 2.0, center_y - th / 2.0
            off = item.get("manual_offset", (0.0, 0.0))
            try:
                ox, oy = float(off[0]), float(off[1])
            except Exception:
                ox, oy = 0.0, 0.0
            item["_anchor_point"] = (center_x, center_y)
            item["anchor_status"] = "Anchor: off (free placement — drag to move/resize)"
            return (tx + ox, ty + oy, tw, th)

        if not bounds:
            return None
        x, y, bw, bh = bounds
        center_x = x + bw / 2.0
        touches_top = y <= EDGE_TOLERANCE_PX
        touches_bottom = (y + bh) >= frame_h - EDGE_TOLERANCE_PX
        touches_left = x <= EDGE_TOLERANCE_PX
        touches_right = (x + bw) >= frame_w - EDGE_TOLERANCE_PX
        touches_frame = touches_top or touches_bottom or touches_left or touches_right
        if mode in ("bottom", "middle"):
            anchor = mode
            source = "manual"
            item["_feet"] = mode
        else:
            guess = feet_in_frame(alpha) if alpha is not None else None
            if guess is not None:
                anchor = guess
            else:
                anchor = "middle" if touches_frame else "bottom"
            source = "auto (sitting — touches frame)" if anchor == "middle" else "auto (standing — touches no frame edge)"
            item["_feet"] = anchor

        v_anchor = "center"
        if anchor == "middle":
            tw = float(bw)
            th = img_h * (tw / img_w)
            tx = center_x - tw / 2.0
            if touches_bottom and not touches_top:
                ty = float(y)
                v_anchor = "top"
                align = "feet cropped — PNG head aligned with yours, body overflows below"
            elif touches_top and not touches_bottom:
                ty = float(y + bh) - th
                v_anchor = "bottom"
                align = "head cropped — PNG feet aligned with yours, head overflows above"
            else:
                ty = (y + bh / 2.0) - th / 2.0
                v_anchor = "center"
                align = "cropped both ends — PNG centered on your visible body"
            item["anchor_status"] = f"Anchor: middle ({source}) — {align}"
        else:
            v_anchor = "bottom"
            scale = min(bw / img_w, bh / img_h)
            tw = img_w * scale
            th = img_h * scale
            tx = center_x - tw / 2.0
            ty = float(y + bh) - th
            item["anchor_status"] = f"Anchor: bottom ({source}) — PNG will stand on your feet"

        try:
            factor = float(item.get("size_scale", 1.0))
        except (TypeError, ValueError):
            factor = 1.0
        if factor != 1.0:
            factor = max(0.10, min(3.0, factor))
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
                anchor_y = ty + th
                tw *= factor
                th *= factor
                tx = center_x - tw / 2.0
                ty = anchor_y - th

        # Fixed point that the auto-placed rect scales around as size_scale
        # changes; used by preview corner-drag resizing to keep the opposite
        # corner anchored without drift.
        anchor_y = float(y + bh) if v_anchor == "bottom" else (
            float(y) if v_anchor == "top" else float(y + bh / 2.0))
        item["_anchor_point"] = (center_x, anchor_y)

        off = item.get("manual_offset", (0.0, 0.0))
        try:
            ox, oy = float(off[0]), float(off[1])
        except Exception:
            ox, oy = 0.0, 0.0
        tx += ox
        ty += oy
        return (tx, ty, tw, th)

    def _probe_anchor(self, person_mask, frame_shape):
        """Update live anchor indicator for the first/selected-ish item."""
        # Use first PNG as representative for status label (simple).
        with self._lock:
            item = self.pngs[0] if self.pngs else None
        if item is None:
            self.anchor_status = "Anchor: no PNG added"
            return
        mode = str(item.get("anchor_mode", "auto") or "auto").lower()
        if mode not in ("auto", "bottom", "middle", "none"):
            mode = "auto"
        if mode == "none":
            item["_feet"] = None
            item["anchor_status"] = "Anchor: off (free placement — drag to move/resize)"
            self.anchor_status = item["anchor_status"]
            return
        if mode in ("bottom", "middle"):
            item["_feet"] = mode
            item["anchor_status"] = f"Anchor: {mode} (manual override)"
            self.anchor_status = item["anchor_status"]
            return
        if person_mask is None:
            item["anchor_status"] = "Anchor: no person detected"
            self.anchor_status = item["anchor_status"]
            return
        alpha = _mask_alpha(person_mask)
        guess = feet_in_frame(alpha)
        if guess == "middle":
            item["_feet"] = "middle"
            item["anchor_status"] = (
                "Anchor: middle (auto · sitting — your silhouette touches "
                "a frame edge) — PNG aligned with your visible body, cropped like you")
        elif guess == "bottom":
            item["_feet"] = "bottom"
            item["anchor_status"] = (
                "Anchor: bottom (auto · standing — your silhouette touches "
                "no frame edge, feet visible) — PNG will stand on your feet")
        else:
            item["anchor_status"] = "Anchor: no person detected"
        self.anchor_status = item["anchor_status"]

    def _capture(self, item, frame, background, person_mask):
        img = self.get_trimmed(item)
        if img is not None and item.get("placement") is None:
            mode = str(item.get("anchor_mode", "auto") or "auto").lower()
            alpha = _mask_alpha(person_mask) if person_mask is not None else None
            bounds = _person_bounds(alpha) if alpha is not None else None
            if mode == "none" or bounds:
                item["placement"] = self._compute_placement(
                    item, bounds, frame.shape, img.shape, alpha=alpha)

    def _clear(self, item):
        item["bg_snapshot"] = None
        item["placement"] = None

    # -------------------------------------------------------------- drawing
    def _paste_png(self, base, img, placement, alpha):
        tx, ty, tw, th = placement
        frame_h, frame_w = base.shape[:2]
        size = 0.92 + 0.08 * _smoothstep(alpha)
        cur_w = max(1, int(round(tw * size)))
        cur_h = max(1, int(round(th * size)))
        center_x = tx + tw / 2.0
        center_y = ty + th / 2.0
        cur_x = int(round(center_x - cur_w / 2.0))
        cur_y = int(round(center_y - cur_h / 2.0))

        x0, y0 = max(0, cur_x), max(0, cur_y)
        x1, y1 = min(frame_w, cur_x + cur_w), min(frame_h, cur_y + cur_h)
        if x1 <= x0 or y1 <= y0:
            return base

        # Resize only the visible slice (huge win when image is partly/mostly offscreen).
        src_x0 = max(0, x0 - cur_x)
        src_y0 = max(0, y0 - cur_y)
        src_x1 = src_x0 + (x1 - x0)
        src_y1 = src_y0 + (y1 - y0)
        scale_x = img.shape[1] / float(cur_w)
        scale_y = img.shape[0] / float(cur_h)
        ix0 = max(0, int(np.floor(src_x0 * scale_x)))
        iy0 = max(0, int(np.floor(src_y0 * scale_y)))
        ix1 = min(img.shape[1], int(np.ceil(src_x1 * scale_x)))
        iy1 = min(img.shape[0], int(np.ceil(src_y1 * scale_y)))
        if ix1 <= ix0 or iy1 <= iy0:
            return base
        src_img = img[iy0:iy1, ix0:ix1]
        dst_w = max(1, x1 - x0)
        dst_h = max(1, y1 - y0)
        interp = cv2.INTER_AREA if (dst_w * dst_h) < (src_img.shape[0] * src_img.shape[1]) else cv2.INTER_LINEAR
        src = cv2.resize(src_img, (dst_w, dst_h), interpolation=interp)

        roi = base[y0:y1, x0:x1].astype(np.float32)
        if src.shape[2] == 4:
            a = (src[:, :, 3].astype(np.float32) / 255.0) * alpha
            if a.ndim == 2:
                a = a[..., None]
            # Fast path: fully opaque/transparent pixels avoid per-pixel blend math.
            if alpha >= 0.999 and float(a.min()) >= 0.999:
                base[y0:y1, x0:x1] = src[:, :, :3]
                return base
            mask = a > 0.001
            if not np.any(mask):
                return base
            if np.all(mask):
                patch = src[:, :, :3].astype(np.float32)
                base[y0:y1, x0:x1] = (patch * a + roi * (1.0 - a)).astype(np.uint8)
                return base
            # Blend only where alpha is present.
            mask2 = mask[..., 0]
            patch = src[:, :, :3].astype(np.float32)
            blended = (patch[mask2] * a[mask2] + roi[mask2] * (1.0 - a[mask2]))
            roi[mask2] = blended
            base[y0:y1, x0:x1] = roi.astype(np.uint8)
        else:
            if alpha >= 0.999:
                base[y0:y1, x0:x1] = src[:, :, :3]
            else:
                patch = src[:, :, :3].astype(np.float32)
                base[y0:y1, x0:x1] = (patch * alpha + roi * (1.0 - alpha)).astype(np.uint8)
        return base

    # -------------------------------------------------------------- hit test
    def hit_test(self, frame_x, frame_y):
        """Return topmost PNG item id whose current placement contains point."""
        with self._lock:
            return self._hit_test_locked(frame_x, frame_y)

    def _hit_test_locked(self, frame_x, frame_y):
        # iterate in reverse so last-added (drawn last/topmost) is picked first
        for item in reversed(self.pngs):
            p = item.get("placement")
            a = float(item.get("alpha", 0.0))
            if not p or a <= 0.01:
                continue
            tx, ty, tw, th = p
            if tx <= frame_x <= tx + tw and ty <= frame_y <= ty + th:
                return item.get("id")
        return None

    # -------------------------------------------------------------- contract
    def apply(self, frame, background, person_mask, active, dt, raw_frame=None):
        with self._lock:
            return self._apply_locked(frame, background, person_mask, active, dt, raw_frame)

    def _apply_locked(self, frame, background, person_mask, active, dt, raw_frame=None):
        # Probe anchor status using current mask/frame (for UI label)
        try:
            self._probe_anchor(person_mask, frame.shape)
        except Exception:
            pass

        if not self.pngs:
            # No PNGs: behave as pass-through (old effect used to vanish without image; but add_png with no pngs means nothing to add)
            self._sync_compat_from_first()
            return frame.copy()

        step_dt = float(dt) if dt else 0.016
        if self.fade_seconds and self.fade_seconds > 0:
            step = step_dt / float(self.fade_seconds)
        else:
            step = 1.0

        # Update per-item alpha/placement. PNGs composite over the live frame;
        # hiding the user is handled separately by the manual Disappear toggle.
        any_visible = False
        for item in self.pngs:
            if active and not item.get("was_active", False):
                self._clear(item)
                self._capture(item, frame, background, person_mask)
            item["was_active"] = bool(active)

            if active:
                img = self.get_trimmed(item)
                if img is not None and item.get("placement") is None:
                    self._capture(item, frame, background, person_mask)

            a = float(item.get("alpha", 0.0))
            if active:
                a = min(1.0, a + step)
            else:
                a = max(0.0, a - step)
            item["alpha"] = a

            if a <= 0.0 and not active:
                self._clear(item)
            if a > 0.0:
                any_visible = True

        self._sync_compat_from_first()
        if not any_visible:
            return frame.copy()

        base = frame.copy()

        # Draw each PNG at its own alpha.
        for item in self.pngs:
            a = float(item.get("alpha", 0.0))
            if a <= 0.0:
                continue
            img = self.get_trimmed(item)
            placement = item.get("placement")
            if img is None or placement is None:
                continue
            base = self._paste_png(base, img, placement, a)
        return base


