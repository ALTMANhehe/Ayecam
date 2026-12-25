"""Face Overlay effect for Ayecam.

Overlays an image (PNG with transparency) on the detected face region
when active. Toggle on/off via a single button.

Plugin contract (see effects/__init__.py):

    class FaceOverlayEffect(Effect):
        name = "face_overlay"

        def apply(self, frame, background, person_mask, active, dt) -> np.ndarray:
            ...
"""

import os
import time
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.vision import FaceDetector, FaceDetectorOptions
from mediapipe.tasks.python.core.base_options import BaseOptions

from engine.effects.base import Effect

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
MODEL_FACE_PATH = os.path.join(PROJECT_ROOT, "face_detector.tflite")

# Pick an overlay image (PNG with alpha channel preferred)
OVERLAY_IMAGE_PATH = os.path.join(HERE, "assets", "sharingan.png")


def overlay_image_on_face(frame, x, y, w, h, overlay_img):
    """Overlay a (possibly transparent) image onto the face region."""
    if overlay_img is None:
        return frame
    H, W = frame.shape[:2]
    # Expand region a bit
    pad_x = int(w * 0.2)
    pad_y = int(h * 0.2)
    x0 = max(0, x - pad_x)
    y0 = max(0, y - pad_y)
    x1 = min(W, x + w + pad_x)
    y1 = min(H, y + h + pad_y)
    roi_w = x1 - x0
    roi_h = y1 - y0
    if roi_w <= 0 or roi_h <= 0:
        return frame

    resized = cv2.resize(overlay_img, (roi_w, roi_h), interpolation=cv2.INTER_AREA)

    if resized.shape[2] == 4:
        # Has alpha channel
        alpha = resized[:, :, 3] / 255.0
        alpha = np.stack([alpha] * 3, axis=-1)
        overlay_rgb = resized[:, :, :3]
        roi = frame[y0:y1, x0:x1].astype(np.float32)
        blended = (overlay_rgb.astype(np.float32) * alpha +
                   roi * (1.0 - alpha))
        frame[y0:y1, x0:x1] = blended.astype(np.uint8)
    else:
        frame[y0:y1, x0:x1] = resized[:, :, :3]
    return frame


class FaceOverlayEffect(Effect):
    name = "face_overlay"

    def __init__(self):
        self.detector = None
        self.cascade = None
        self._detector_ready = False
        self.overlay_img = None
        self.fade_seconds = 1.0
        self.active_since = None
        self.inactive_since = time.monotonic()

        # Load overlay image
        if os.path.exists(OVERLAY_IMAGE_PATH):
            self.overlay_img = cv2.imread(OVERLAY_IMAGE_PATH, cv2.IMREAD_UNCHANGED)

    def _ensure_detector(self):
        """Create the detector only when this effect is actually used.

        Building a MediaPipe detector at plugin-load time costs a lot of
        memory, so doing it for every effect at startup can get the whole app
        killed before the camera is even started.
        """
        if self._detector_ready:
            return
        self._detector_ready = True

        if os.path.exists(MODEL_FACE_PATH):
            try:
                opts = FaceDetectorOptions(
                    base_options=BaseOptions(model_asset_path=MODEL_FACE_PATH),
                    running_mode=vision.RunningMode.IMAGE,
                )
                self.detector = FaceDetector.create_from_options(opts)
            except Exception:
                self.detector = None

        if self.detector is None:
            cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            if os.path.exists(cascade_path):
                self.cascade = cv2.CascadeClassifier(cascade_path)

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
        factor = self._alpha_factor(active, time.monotonic())
        if factor <= 0:
            return frame

        self._ensure_detector()

        # Prefer faces detected on the clean raw frame (e.g. face_overlay
        # running after face_pixelate): a pixelated face may fail detection.
        detect_frame = raw_frame if raw_frame is not None else out

        # MediaPipe
        if self.detector is not None:
            try:
                rgb = cv2.cvtColor(detect_frame, cv2.COLOR_BGR2RGB)
                mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                res = self.detector.detect(mp_img)
                for det in res.detections:
                    bb = det.bounding_box
                    x, y, w, h = int(bb.origin_x), int(bb.origin_y), int(bb.width), int(bb.height)
                    # overlay with fade
                    if self.overlay_img is None:
                        continue
                    Hf, Wf = out.shape[:2]
                    pad_x = int(w * 0.2)
                    pad_y = int(h * 0.2)
                    x0 = max(0, x - pad_x)
                    y0 = max(0, y - pad_y)
                    x1 = min(Wf, x + w + pad_x)
                    y1 = min(Hf, y + h + pad_y)
                    roi_w = x1 - x0
                    roi_h = y1 - y0
                    if roi_w <= 0 or roi_h <= 0:
                        continue
                    resized = cv2.resize(self.overlay_img, (roi_w, roi_h), interpolation=cv2.INTER_AREA)
                    if resized.shape[2] == 4:
                        alpha = (resized[:, :, 3] / 255.0) * factor
                        alpha = np.stack([alpha] * 3, axis=-1)
                        overlay_rgb = resized[:, :, :3]
                        roi = out[y0:y1, x0:x1].astype(np.float32)
                        blended = (overlay_rgb.astype(np.float32) * alpha +
                                   roi * (1.0 - alpha))
                        out[y0:y1, x0:x1] = blended.astype(np.uint8)
                    else:
                        out[y0:y1, x0:x1] = cv2.addWeighted(resized[:, :, :3], factor, out[y0:y1, x0:x1], 1.0 - factor, 0)
                return out
            except Exception:
                pass

        # Haar fallback
        if self.cascade is not None and not self.cascade.empty():
            try:
                gray = cv2.cvtColor(detect_frame, cv2.COLOR_BGR2GRAY)
                faces = self.cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
                for (x, y, w, h) in faces:
                    Hf, Wf = out.shape[:2]
                    pad_x = int(w * 0.2)
                    pad_y = int(h * 0.2)
                    x0 = max(0, x - pad_x)
                    y0 = max(0, y - pad_y)
                    x1 = min(Wf, x + w + pad_x)
                    y1 = min(Hf, y + h + pad_y)
                    roi_w = x1 - x0
                    roi_h = y1 - y0
                    if roi_w <= 0 or roi_h <= 0:
                        continue
                    resized = cv2.resize(self.overlay_img, (roi_w, roi_h), interpolation=cv2.INTER_AREA)
                    if resized.shape[2] == 4:
                        alpha = (resized[:, :, 3] / 255.0) * factor
                        alpha = np.stack([alpha] * 3, axis=-1)
                        overlay_rgb = resized[:, :, :3]
                        roi = out[y0:y1, x0:x1].astype(np.float32)
                        blended = (overlay_rgb.astype(np.float32) * alpha +
                                   roi * (1.0 - alpha))
                        out[y0:y1, x0:x1] = blended.astype(np.uint8)
                    else:
                        out[y0:y1, x0:x1] = cv2.addWeighted(resized[:, :, :3], factor, out[y0:y1, x0:x1], 1.0 - factor, 0)
                return out
            except Exception:
                pass

        return out
