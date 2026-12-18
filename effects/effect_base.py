"""Effect plugin base contract for Ayecam.

Every effect plugin defines a class that subclasses ``Effect``, exposes a
``name`` attribute, and implements ``apply(frame, background, person_mask,
active, dt) -> np.ndarray``.

Plugin contract::

    class MyEffect(Effect):
        name = "my_effect"

        def apply(self, frame, background, person_mask, active, dt):
            # frame   : current camera frame (BGR uint8)
            # background : captured background frame (BGR uint8) or None
            # person_mask : person segmentation mask (uint8, 255 = person) or None
            # active   : bool — is the effect currently triggered?
            # dt       : seconds since last frame
            return frame
"""


class Effect:
    name = None

    def apply(self, frame, background, person_mask, active, dt, raw_frame=None):
        """Apply the effect to a single frame.

        ``raw_frame`` (optional) is the clean camera frame before any effects
        were composited. Effects that do their own face detection should run on
        ``raw_frame`` so overlay art containing faces isn't mistaken for a real
        face to censor / redraw.

        Default implementation returns ``frame`` unchanged.
        """
        return frame


# ---------------------------------------------------------------------------
# Shared person-mask helpers
# ---------------------------------------------------------------------------

def mask_alpha(mask):
    """Return the segmentation mask as float32 alpha in [0, 1] (None-safe)."""
    import numpy as np

    if mask is None:
        return None
    alpha = mask.astype(np.float32)
    peak = float(alpha.max()) if alpha.size else 0.0
    if peak > 1.0:
        alpha = alpha / 255.0
    return alpha


def person_bounds(alpha):
    """Bounding box (x, y, w, h) of confident person pixels, or None."""
    import numpy as np

    if alpha is None:
        return None
    rows, cols = np.nonzero(alpha > 0.25)
    if rows.size == 0:
        return None
    x0, x1 = int(cols.min()), int(cols.max())
    y0, y1 = int(rows.min()), int(rows.max())
    return x0, y0, x1 - x0 + 1, y1 - y0 + 1


FRAME_EDGE_TOLERANCE_PX = 2    # within this many px of an edge = touching it


def feet_in_frame(alpha, prev=None):
    """Guess whether feet are in frame from a person mask.

    Rule (deliberately simple, based on the silhouette's bounding box):

    * Silhouette touches any frame edge -> you're sitting/cropped ->
      "middle".
    * Silhouette touches no frame edge (you fit fully in frame, feet
      visible) -> you're standing -> "bottom".

    ``prev`` is accepted for API compatibility and ignored.

    Returns "bottom" (standing -> anchor at the bottom),
    "middle" (sitting/cropped -> anchor at the middle), or None when
    there is no usable person mask.
    """
    if alpha is None or alpha.ndim < 2:
        return None
    bounds = person_bounds(alpha)
    if bounds is None:
        return None
    frame_h, frame_w = alpha.shape[:2]
    if frame_h <= 0 or frame_w <= 0:
        return None
    x, y, w, h = bounds
    touches_frame = (
        x <= FRAME_EDGE_TOLERANCE_PX
        or y <= FRAME_EDGE_TOLERANCE_PX
        or (x + w) >= frame_w - FRAME_EDGE_TOLERANCE_PX
        or (y + h) >= frame_h - FRAME_EDGE_TOLERANCE_PX
    )
    return "middle" if touches_frame else "bottom"
