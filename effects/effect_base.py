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
