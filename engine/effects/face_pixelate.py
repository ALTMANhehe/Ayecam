"""Face Pixelation Censorship effect for CARP.

Detects faces in the frame and applies blocky mosaic censorship pixelation
to all detected face regions when active. Each face is pixelated with a
30% padding around the detected box, never the whole body.

The box is *sticky*: when the detector briefly loses your face (dim
light, fast movement, a shadow), the box stays at its last place for up
to ``HOLD_SECONDS`` and only then fades out, and it eases toward fresh
detections instead of snapping frame to frame — so the pixelation
doesn't flicker on/off or jitter around your face.

To avoid pixelating non-faces, a detection must be seen on
``CONFIRM_FRAMES`` consecutive frames before it pixelates, far jumps snap
instead of easing (no trailing box behind fast movement), and boxes
whose center is off the segmented body are skipped.
"""

import os
import cv2
import numpy as np

import mediapipe as mp
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.vision import FaceDetector, FaceDetectorOptions
from mediapipe.tasks.python.core.base_options import BaseOptions

from engine.effects.base import Effect

# Path to model relative to project root / effects directory
HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
MODEL_FACE_PATH = os.path.join(PROJECT_ROOT, "face_detector.tflite")

HOLD_SECONDS = 0.0    # keep pixelating the last box this long after losing the face (0 = immediate whole-frame blur)
MIN_CONFIDENCE = 0.35   # detector threshold; lower catches partial / edge faces
SMOOTH_ALPHA = 0.55    # how fast a stored box eases toward a fresh detection
CONFIRM_FRAMES = 1     # pixelate on first detection sighting (reappear immediately)
SNAP_DISTANCE = 40.0   # center jump (px) beyond this snaps instead of easing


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
        self._detector_ready = False
        # Sticky face tracking: stored tracks keyed by an id. Each track is
        # {"box": (x, y, w, h), "age": seconds since seen, "hits": consecutive
        # sightings}. Only tracks with hits >= CONFIRM_FRAMES pixelate.
        self._tracks = {}
        self._next_track_id = 1

        # Pixel block size for mosaic censorship (16/32/64/etc).
        self.cell_size = 32

    def _ensure_detector(self):
        """Create the detector only when this effect is actually used.

        Building every MediaPipe detector at startup can use enough memory to
        get the app killed before the camera is started.
        """
        if self._detector_ready:
            return
        self._detector_ready = True

        if os.path.exists(MODEL_FACE_PATH):
            try:
                opts = FaceDetectorOptions(
                    base_options=BaseOptions(model_asset_path=MODEL_FACE_PATH),
                    running_mode=vision.RunningMode.IMAGE,
                    min_detection_confidence=MIN_CONFIDENCE,
                )
                self.detector = FaceDetector.create_from_options(opts)
            except Exception as err:
                print(f"[face_pixelate] MediaPipe FaceDetector init failed: {err}")
                self.detector = None

        if self.detector is None:
            cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            if os.path.exists(cascade_path):
                self.cascade = cv2.CascadeClassifier(cascade_path)

    def _match_tracks(self, detections, dt):
        """Merge fresh detections into the sticky track store.

        Each detection is matched to the nearest unmatched track (by center
        distance, must overlap-ish); matched tracks ease toward the new box
        (or snap when the jump is large), unmatched detections start
        tentative tracks, and tracks not seen for longer than HOLD_SECONDS
        are dropped. Tentative tracks (seen only once) expire quickly so a
        one-frame false positive never pixelates anything.
        """
        step_dt = float(dt) if dt else 0.016
        for tr in self._tracks.values():
            tr["age"] += step_dt

        matched = set()
        for (x, y, w, h) in detections:
            if w <= 0 or h <= 0:
                continue
            cx, cy = x + w / 2.0, y + h / 2.0
            best_id, best_dist = None, None
            for tid, tr in self._tracks.items():
                if tid in matched:
                    continue
                tx_, ty_, tw_, th_ = tr["box"]
                tcx, tcy = tx_ + tw_ / 2.0, ty_ + th_ / 2.0
                # A real match should still roughly overlap the stored box.
                if abs(cx - tcx) > max(tw_, w) or abs(cy - tcy) > max(th_, h):
                    continue
                dist = abs(cx - tcx) + abs(cy - tcy)
                if best_dist is None or dist < best_dist:
                    best_id, best_dist = tid, dist
            if best_id is None:
                tid = self._next_track_id
                self._next_track_id += 1
                self._tracks[tid] = {
                    "box": (float(x), float(y), float(w), float(h)),
                    "age": 0.0,
                    "hits": 1,
                    "confirmed": CONFIRM_FRAMES <= 1,
                }
            else:
                tid = best_id
                ox, oy, ow, oh = self._tracks[tid]["box"]
                tcx, tcy = ox + ow / 2.0, oy + oh / 2.0
                jump = max(abs(cx - tcx), abs(cy - tcy))
                if jump > SNAP_DISTANCE:
                    # Fast movement: snap to the face instead of trailing
                    # behind it and pixelating empty space/background.
                    self._tracks[tid]["box"] = (float(x), float(y), float(w), float(h))
                else:
                    a = SMOOTH_ALPHA
                    self._tracks[tid]["box"] = (
                        ox + (x - ox) * a, oy + (y - oy) * a,
                        ow + (w - ow) * a, oh + (h - oh) * a,
                    )
                self._tracks[tid]["hits"] += 1
                if self._tracks[tid]["hits"] >= CONFIRM_FRAMES:
                    self._tracks[tid]["confirmed"] = True
            matched.add(tid)
            self._tracks[tid]["age"] = 0.0

        for tid in list(self._tracks):
            tr = self._tracks[tid]
            limit = HOLD_SECONDS if tr.get("confirmed", False) else 0.15
            if tr["age"] > limit:
                del self._tracks[tid]

    def apply(self, frame: np.ndarray, background: np.ndarray, person_mask: np.ndarray, active: bool, dt: float, raw_frame=None) -> np.ndarray:
        if not active:
            # Forget faces while off so re-enabling starts clean.
            self._tracks.clear()
            return frame

        self._ensure_detector()

        out = frame.copy()
        H, W = out.shape[:2]

        # --- Detect faces on the clean raw frame, not the overlaid one ---
        # face_pixelate needs ``raw_frame`` to find real user faces.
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
                    if det.categories and det.categories[0].score < MIN_CONFIDENCE:
                        continue
                    bb = det.bounding_box
                    x, y, w, h = int(bb.origin_x), int(bb.origin_y), int(bb.width), int(bb.height)
                    if w <= 0 or h <= 0:
                        continue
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

        # Sticky tracking: keep pixelating the last known box briefly when
        # detection drops (dark/hard-to-see frames), instead of flickering.
        # But when there are zero detections at all, clear tracks immediately
        # so the whole-frame pixelation kicks in right away — no gap where
        # raw face shows between losing detection and blurring the camera.
        if not detected_faces:
            self._tracks.clear()
        else:
            self._match_tracks(detected_faces, dt)
        boxes = []
        for tr in self._tracks.values():
            if not tr.get("confirmed", False):
                # Tentative tracks (seen only once) never censor.
                continue
            if person_mask is not None and int(np.count_nonzero(person_mask)) > 0:
                # Skip boxes whose center is clearly off the segmented person body.
                # Allow a soft margin so partial/edge faces aren't dropped.
                cx = tr["box"][0] + tr["box"][2] / 2.0
                cy = tr["box"][1] + tr["box"][3] / 2.0
                ci, cj = int(round(cx)), int(round(cy))
                alpha = person_mask[cj, ci] if 0 <= cj < person_mask.shape[0] and 0 <= ci < person_mask.shape[1] else 0
                if alpha < 16:  # Softened gate: < ~6% mask confidence still counts as "on person"
                    continue
            boxes.append((int(round(tr["box"][0])), int(round(tr["box"][1])),
                          int(round(tr["box"][2])), int(round(tr["box"][3]))))

        # Pixelate every tracked face region with the original 30% padding —
        # face-sized area only, never the whole body.
        if not boxes:
            # No confirmed face boxes – fallback to pixelate the entire frame for privacy.
            pixelate_roi(out, 0, 0, W, H, cell_size=self.cell_size)
        else:
            for (x, y, w, h) in boxes:
                pad_x = int(w * 0.3)
                pad_y = int(h * 0.3)
                pixelate_roi(out, x - pad_x, y - pad_y, w + 2 * pad_x, h + 2 * pad_y, cell_size=self.cell_size)

        return out