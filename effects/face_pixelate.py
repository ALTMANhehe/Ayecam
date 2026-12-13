"""Face Pixelation Censorship effect for Ayecam.

Detects faces in the frame and applies blocky mosaic censorship pixelation
to all detected face regions when active.

Plugin contract (see effects/__init__.py):

    class FacePixelateEffect(Effect):
        name = "face_pixelate"

        def apply(self, frame, background, person_mask, active, dt) -> np.ndarray:
            ...
"""

import os
import cv2
import numpy as np

import mediapipe as mp
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.vision import FaceDetector, FaceDetectorOptions
from mediapipe.tasks.python.core.base_options import BaseOptions

from effect_base import Effect

# Path to model relative to project root / effects directory
HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(HERE, ".."))
MODEL_FACE_PATH = os.path.join(PROJECT_ROOT, "face_detector.tflite")


def pixelate_roi(frame: np.ndarray, x: int, y: int, w: int, h: int, cell_size: int = 16) -> np.ndarray:
    """Pixelate a bounding box ROI in-place with blocky mosaic censorship pixels."""
    if w <= 0 or h <= 0:
        return frame
    H, W = frame.shape[:2]
    x0 = max(0, int(x))
    y0 = max(0, int(y))
    x1 = min(W, int(x + w))
    y1 = min(H, int(y + h))
    if x1 <= x0 or y1 <= y0:
        return frame
    roi = frame[y0:y1, x0:x1]
    small_h = max(1, roi.shape[0] // cell_size)
    small_w = max(1, roi.shape[1] // cell_size)
    small = cv2.resize(roi, (small_w, small_h), interpolation=cv2.INTER_AREA)
    pixelated = cv2.resize(small, (roi.shape[1], roi.shape[0]), interpolation=cv2.INTER_NEAREST)
    frame[y0:y1, x0:x1] = pixelated
    return frame


class FacePixelateEffect(Effect):
    name = "face_pixelate"

    def __init__(self):
        self.detector = None
        self.cascade = None

        # Try initializing MediaPipe FaceDetector in IMAGE mode first
        if os.path.exists(MODEL_FACE_PATH):
            try:
                opts = FaceDetectorOptions(
                    base_options=BaseOptions(model_asset_path=MODEL_FACE_PATH),
                    running_mode=vision.RunningMode.IMAGE
                )
                self.detector = FaceDetector.create_from_options(opts)
            except Exception as err:
                print(f"[face_pixelate] MediaPipe FaceDetector init failed: {err}")
                self.detector = None

        # Fallback to OpenCV Haar cascade if MediaPipe unavailable
        if self.detector is None:
            cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            if os.path.exists(cascade_path):
                self.cascade = cv2.CascadeClassifier(cascade_path)

    def apply(self, frame: np.ndarray, background: np.ndarray, person_mask: np.ndarray, active: bool, dt: float, raw_frame=None) -> np.ndarray:
        if not active:
            return frame

        out = frame.copy()
        H, W = out.shape[:2]

        # --- Detect faces on the clean raw frame, not the overlaid one ---
        if raw_frame is not None:
            detect_frame = raw_frame.copy()
        else:
            detect_frame = out

        detected_faces = []

        # 1. MediaPipe Face Detector
        if self.detector is not None:
            try:
                rgb = cv2.cvtColor(detect_frame, cv2.COLOR_BGR2RGB)
                mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                res = self.detector.detect(mp_img)
                for det in res.detections:
                    bb = det.bounding_box
                    x, y, w, h = int(bb.origin_x), int(bb.origin_y), int(bb.width), int(bb.height)
                    detected_faces.append((x, y, w, h))
            except Exception as err:
                print(f"[face_pixelate] MediaPipe FaceDetector error: {err}")

        # 2. OpenCV Haar Cascade Fallback
        if self.cascade is not None and not self.cascade.empty():
            try:
                gray = cv2.cvtColor(detect_frame, cv2.COLOR_BGR2GRAY)
                faces = self.cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
                for (x, y, w, h) in faces:
                    # Check if this face is already captured above (avoid dupes)
                    if not any(abs(x - dx) < w + 20 and abs(y - dy) < h + 20
                               for (dx, dy, dw, dh) in detected_faces):
                        detected_faces.append((x, y, w, h))
            except Exception:
                pass

        # Pixelate only the detected face regions on the output
        for (x, y, w, h) in detected_faces:
            # Expand 30% as before
            pad_x = int(w * 0.3)
            pad_y = int(h * 0.3)
            x0 = max(0, x - pad_x)
            y0 = max(0, y - pad_y)
            x1 = min(W, x + w + pad_x)
            y1 = min(H, y + h + pad_y)
            if x1 > x0 and y1 > y0:
                roi = out[y0:y1, x0:x1]
                small_h = max(1, roi.shape[0] // 16)
                small_w = max(1, roi.shape[1] // 16)
                small = cv2.resize(roi, (small_w, small_h), interpolation=cv2.INTER_AREA)
                pixelated = cv2.resize(small, (roi.shape[1], roi.shape[0]), interpolation=cv2.INTER_NEAREST)
                out[y0:y1, x0:x1] = pixelated

        return out
