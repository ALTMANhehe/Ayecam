"""Camera/MediaPipe worker (pipeline).

Ownership (split plan): Person A (Pipeline/camera).
"""

from __future__ import annotations

import os
import time

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.vision import (
    HandLandmarker, HandLandmarkerOptions,
    ImageSegmenter, ImageSegmenterOptions,
    FaceDetector, FaceDetectorOptions,
)
from mediapipe.tasks.python.core.base_options import BaseOptions
import pyvirtualcam

from PyQt6.QtCore import QObject, pyqtSignal

from pipeline import platform as platform_layer
from engine import air_draw
from app.config import (
    HERE, MODEL_HAND, MODEL_SEG, MODEL_FACE,
    GESTURE_HOLD_SECONDS, GESTURE_RELEASE_SECONDS,
    BG_COUNTDOWN_SECONDS, BG_CAPTURE_FRAMES,
)
from engine.gestures import classify_gesture, hands_touch_at_chest, joined_palms, fingers_on_forehead
from ui.settings_store import _chromakey


class CarpWorker(QObject):
    log_signal = pyqtSignal(str)
    effect_sound_triggered = pyqtSignal(str)   # effect name whose assigned sound should play
    finished_signal = pyqtSignal()

    def __init__(self, state: dict):
        super().__init__()
        self.state = state
        self.hand_landmarker = None
        self.segmenter = None
        self.face_detector = None
        self.last_frame_time = time.monotonic()
        self._seg_debug_done = False
        self._gesture_first_log = None
        self._was_active = set()

    def _log(self, message: str):
        print(message, flush=True)
        self.log_signal.emit(message)

    def _try_open_vcam(self, st, width: int, height: int, fps: float):
        """Open pyvirtualcam if the loopback device exists; return None otherwise."""
        try:
            cam = pyvirtualcam.Camera(
                width=width, height=height, fps=fps,
                device=st["vcam_device"],
                fmt=pyvirtualcam.PixelFormat.RGB,
            )
            return cam
        except Exception:
            return None

    @staticmethod
    def _vcam_hint() -> str:
        if platform_layer.IS_WINDOWS:
            return (" Install OBS Studio and start OBS Virtual Camera, then restart CARP. "
                    "In Discord choose 'OBS Virtual Camera' as the camera.")
        if platform_layer.IS_LINUX:
            return (" Linux needs the v4l2loopback kernel module: "
                    "sudo modprobe v4l2loopback video_nr=10 card_label=\"CARP\" exclusive_caps=1 "
                    "(on Fedora: sudo dnf install akmod-v4l2loopback from RPM Fusion first). "
                    "See docs/SETUP.md. CARP will pick it up automatically once loaded.")
        return ""

    def run(self):
        st = self.state
        stop_event = st["stop_event"]
        cap = platform_layer.open_camera(st["camera_index"])
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, st["width"])
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, st["height"])
        cap.set(cv2.CAP_PROP_FPS, st["fps"])
        cam = None
        try:
            if not cap.isOpened():
                self._log(f"ERROR: could not open camera {platform_layer.camera_label(st['camera_index'])}")
                return

            def make_base_options(model):
                return BaseOptions(model_asset_path=os.path.join(HERE, model))

            missing = []
            for model_name in (MODEL_HAND, MODEL_SEG, MODEL_FACE):
                model_path = os.path.join(HERE, model_name)
                if not os.path.exists(model_path):
                    missing.append(model_name)
            if missing:
                self._log("WARNING: missing model file(s): " + ", ".join(missing))
                self._log("Put the missing model files in the project folder, then restart.")

            try:
                hand_opts = HandLandmarkerOptions(
                    base_options=make_base_options(MODEL_HAND),
                    running_mode=vision.RunningMode.VIDEO,
                    num_hands=2,
                    min_hand_detection_confidence=0.6,
                    min_hand_presence_confidence=0.6,
                    min_tracking_confidence=0.6,
                )
                seg_opts = ImageSegmenterOptions(
                    base_options=make_base_options(MODEL_SEG),
                    running_mode=vision.RunningMode.VIDEO,
                    output_category_mask=True,
                    output_confidence_masks=True,
                )
                self.hand_landmarker = HandLandmarker.create_from_options(hand_opts)
                self.segmenter = ImageSegmenter.create_from_options(seg_opts)
                face_opts = FaceDetectorOptions(
                    base_options=make_base_options(MODEL_FACE),
                )
                self.face_detector = FaceDetector.create_from_options(face_opts)
                st["models_ready"] = True
                self._log("MediaPipe models loaded (VIDEO mode). Hand + segmentation + face ready.")
            except Exception as exc:
                self._log(f"ERROR initializing MediaPipe: {exc}")
                st["models_ready"] = False
                self._log("Tip: check that the .task/.tflite model files exist and are not corrupted.")

            # Try to open the virtual camera at the configured resolution.
            # If that fails (e.g., the physical camera provides a different size,
            # or v4l2loopback isn't loaded yet), we will retry with the actual
            # frame dimensions.
            cam = self._try_open_vcam(st, st["width"], st["height"], st["fps"])
            if cam is not None:
                self._log(f"Virtual camera on {st['vcam_device']} "
                          f"({st['width']}x{st['height']}@{st['fps']:.0f}fps)")
            else:
                exc = "Device does not exist" if platform_layer.IS_LINUX else "unavailable"
                self._log(f"WARNING: virtual camera unavailable ({exc}) — running preview only."
                          f"{self._vcam_hint()}")
            last_vcam_retry = time.monotonic()

            self.last_frame_time = time.monotonic()
            while not stop_event.is_set():
                t0 = time.monotonic()
                ret, frame = cap.read()
                if not ret:
                    time.sleep(0.01)
                    continue
                frame = cv2.flip(frame, 1)  # selfie view

                # Auto-pick-up the virtual camera if v4l2loopback is loaded
                # (or OBS Virtual Camera is started) after CARP started.
                if cam is None and t0 - last_vcam_retry >= 2.0:
                    last_vcam_retry = t0
                    if platform_layer.IS_LINUX and st["vcam_device"] == platform_layer.DEFAULT_VCAM_DEVICE_LINUX:
                        found = platform_layer.find_vcam_device()
                        if found != st["vcam_device"]:
                            st["vcam_device"] = found
                    cam = self._try_open_vcam(st, frame.shape[1], frame.shape[0], st["fps"])
                    if cam is not None:
                        self._log(f"Virtual camera on {st['vcam_device']} "
                                  f"({frame.shape[1]}x{frame.shape[0]}@{st['fps']:.0f}fps)")

                st["vcam"] = cam
                self._process_frame(frame, t0)
                if st.get("vcam") is None:
                    cam = None  # send error disabled it; allow retry
        except Exception as exc:  # pragma: no cover - device errors etc.
            self._log(f"ERROR: {exc}")
        finally:
            cap.release()
            if cam is not None:
                try:
                    cam.close()
                except Exception:
                    pass
            st["models_ready"] = False
            with st["frame_lock"]:
                st["latest_preview"] = None
                st["latest_output"] = None
            self._log("Stopped.")
            self.finished_signal.emit()

    def _air_draw_erase_at(self, st, pt, radius):
        air_draw.erase_at(st, pt, radius)

    def _update_air_draw(self, st, hands, frame_shape):
        air_draw.update(st, hands, frame_shape)

    def _render_air_draw(self, frame, st):
        air_draw.render(frame, st)

    def _process_frame(self, frame, t0):
        st = self.state
        cam = st.get("vcam")
        person_mask = None
        detected_gesture = None
        hands = []
        dt = t0 - self.last_frame_time
        self.last_frame_time = t0
        if dt <= 0 or dt > 0.5:
            dt = 1.0 / st["fps"]

        # Track actual FPS (exponential moving average)
        inst_fps = 1.0 / dt if dt > 0 else st["fps"]
        if "actual_fps" not in st:
            st["actual_fps"] = inst_fps
        else:
            st["actual_fps"] = st["actual_fps"] * 0.9 + inst_fps * 0.1

        timestamp_ms = int(time.monotonic() * 1000)
        now = time.monotonic()
        gesture_list = st["gesture_list"]
        bindings = st["bindings"]
        gesture_state = st["gesture_state"]

        if st["models_ready"]:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

            hand_result = self.hand_landmarker.detect_for_video(mp_image, timestamp_ms)
            hands = hand_result.hand_landmarks or []

            seg_result = self.segmenter.segment_for_video(mp_image, timestamp_ms)
            person_mask = self._person_mask(seg_result, frame.shape[:2])
            if person_mask is None or float(person_mask.mean()) == 0.0:
                person_mask = np.zeros(frame.shape[:2], dtype=np.uint8)
                if not self._seg_debug_done:
                    self._seg_debug_done = True
                    try:
                        cm = np.asarray(seg_result.category_mask.numpy_view())
                        self._log(f"DEBUG seg: category_mask shape={cm.shape} "
                                  f"min={cm.min():.3f} max={cm.max():.3f} mean={cm.mean():.3f}")
                    except Exception as e:
                        self._log(f"DEBUG seg: category_mask error: {e}")

            faces = []
            if self.face_detector is not None:
                try:
                    face_result = self.face_detector.detect_for_video(mp_image, timestamp_ms)
                    for detection in face_result.detections:
                        bb = detection.bounding_box
                        faces.append((bb.origin_x, bb.origin_y, bb.width, bb.height))
                except Exception:
                    faces = []

            if len(hands) >= 2:
                if hands_touch_at_chest(hands, st["width"], st["height"], person_mask):
                    detected_gesture = "two_hands_chest"
                elif joined_palms(hands, st["width"], st["height"]):
                    detected_gesture = "joined_palms"
            if detected_gesture is None and len(hands) >= 1:
                single = classify_gesture(hands[0])
                if single in ("two_finger_seal", "open_palm", "closed_fist", "pointing_index"):
                    detected_gesture = single
            if detected_gesture is None and len(hands) >= 1 and faces:
                if fingers_on_forehead(hands, faces, st["width"], st["height"]):
                    detected_gesture = "fingers_forehead"

            if detected_gesture:
                st["last_detected_gesture"] = detected_gesture
                st["last_detected_time"] = now
                if self._gesture_first_log != detected_gesture:
                    self._gesture_first_log = detected_gesture
                    mnz = int(np.count_nonzero(person_mask)) if person_mask is not None else -1
                    self._log(f"Gesture detected: {detected_gesture} (mask pixels: {mnz})")
            else:
                if now - st["last_detected_time"] > 1.0:
                    st["last_detected_gesture"] = None

        # Gestures master toggle
        if not bool(st.get("gestures_enabled", True)):
            st["last_detected_gesture"] = None
            detected_gesture = None
        st["gesture_status"] = ("Hand: gestures disabled"
                                 if not bool(st.get("gestures_enabled", True))
                                 else (f"Hand: {st['last_detected_gesture']}"
                                       if st["last_detected_gesture"] else "Hand: not detected"))

        # Air draw (pinch thumb+index) / erase (closed fist) - separate from gesture effects
        if st["models_ready"] and bool(st.get("air_draw_enabled", False)):
            try:
                hands_list = hands if "hands" in locals() else []
                self._update_air_draw(st, hands_list, frame.shape)
                if not st.get("_air_draw_ok_logged"):
                    st["_air_draw_ok_logged"] = True
                    self._log("Air draw active (pinch thumb+index to draw, closed fist to erase)")
            except Exception as e:
                if not st.get("_air_draw_err_logged"):
                    st["_air_draw_err_logged"] = True
                    self._log(f"Air draw error: {e}")
        else:
            cur = st.get("air_draw_current")
            if isinstance(cur, dict) and len(cur.get("points") or []) >= 2:
                st.setdefault("air_draw_strokes", []).append(cur)
            st["air_draw_current"] = None
            st["air_draw_pinching"] = False
            st["air_draw_erasing"] = False
            st["air_draw_last"] = None

        # Live Add PNG anchor indicator: run this cheap probe every frame.
        try:
            _tx_probe = st["loader"].instances.get("add_png") or st["loader"].instances.get("transform_png")
            if _tx_probe is not None and hasattr(_tx_probe, "_probe_anchor"):
                _tx_probe._probe_anchor(person_mask, frame.shape)
                st["transform_status"] = getattr(_tx_probe, "anchor_status", "") or ""
        except Exception:
            pass

        # --- gesture debounce / toggle logic ---
        gestures_enabled = bool(st.get("gestures_enabled", True))
        for gesture in gesture_list:
            s = gesture_state[gesture]
            detected = (detected_gesture == gesture) and gestures_enabled
            s["just_pressed"] = False
            if gesture in st["gesture_gates"]:
                gate = st["gesture_gates"][gesture]
                just_pressed = gate.update(detected, now)
                s["just_pressed"] = just_pressed
                if just_pressed:
                    s["pressed"] = True
                    s["press_start"] = now
                elif detected:
                    s["pressed"] = True
                    s["release_start"] = None
                else:
                    if s["release_start"] is None:
                        s["release_start"] = now
                    if (now - s["release_start"]) >= GESTURE_RELEASE_SECONDS:
                        s["pressed"] = False
                        s["release_start"] = None
            else:
                if detected:
                    if s["press_start"] is None:
                        s["press_start"] = now
                    if not s["pressed"] and s["press_start"] is not None \
                            and (now - s["press_start"]) >= GESTURE_HOLD_SECONDS:
                        s["pressed"] = True
                        s["just_pressed"] = True
                    s["release_start"] = None
                else:
                    if s["pressed"]:
                        if s["release_start"] is None:
                            s["release_start"] = now
                        if (now - s["release_start"]) >= GESTURE_RELEASE_SECONDS:
                            s["pressed"] = False
                            s["press_start"] = None
                            s["release_start"] = None
                    else:
                        s["press_start"] = None
                        s["release_start"] = None



        # --- apply effects ---
        out = frame.copy()
        applied_effects = set()
        candidate_effects = set()
        for gesture in gesture_list:
            effect_name = bindings.get(gesture, {}).get("effect", "(None)")
            if effect_name != "(None)":
                candidate_effects.add(effect_name)
        for k in st["forced_effects"]:
            candidate_effects.add(k)

        # Face pixelate runs first on the clean frame; overlays draw
        # afterwards, so faces inside overlay art aren't detected/censored.
        # face_pixelate needs ``raw_frame`` to find real user faces.
        def _effect_priority(name):
            if name == "face_pixelate":
                return 0
            if name in ("disappear", "watchdog-Ayelinn(WIP)"):
                return 1  # replaces you with the background, beneath overlays
            if name in ("face_overlay", "full_overlay", "transform_png", "add_png"):
                return 2
            if name == "text_overlay":
                return 3  # drawn last, on top of everything
            return 1

        loader = st["loader"]
        # Map legacy "transform_png" binding/forced key onto the renamed "add_png" plugin.
        if "transform_png" in candidate_effects and "add_png" in loader.instances:
            candidate_effects.discard("transform_png")
            candidate_effects.add("add_png")
        for effect_name in sorted(candidate_effects, key=_effect_priority):
            if effect_name == "(None)" or effect_name not in loader.instances:
                continue
            if effect_name in applied_effects:
                continue
            applied_effects.add(effect_name)

            active = bool(st["forced_effects"].get(effect_name, False))
            if effect_name == "add_png":
                active = active or bool(st["forced_effects"].get("transform_png", False))
            for gesture in gesture_list:
                binding = bindings.get(gesture, {})
                bound_name = binding.get("effect", "(None)")
                if effect_name == "add_png" and bound_name == "transform_png":
                    bound_name = "add_png"
                if bound_name == effect_name:
                    mode = binding.get("mode", "hold")
                    s = gesture_state[gesture]
                    if mode == "hold":
                        active = active or s["pressed"]
                    else:
                        active = active or st["effect_toggles"].get(gesture, False)
                        if s["just_pressed"]:
                            st["effect_toggles"][gesture] = not st["effect_toggles"].get(gesture, False)
                            active = active or st["effect_toggles"][gesture]
                    break

            effect = loader.instances[effect_name]
            try:
                effect_apply = effect.apply
                try:
                    out = effect_apply(out, st["background"], person_mask, active, dt, raw_frame=frame)
                except TypeError:
                    out = effect_apply(out, st["background"], person_mask, active, dt)
                # Log only on the rising edge (the Tkinter build logged
                # every frame while active, flooding the status view).
                if active and effect_name not in self._was_active:
                    self._log(f"Effect '{effect_name}' ACTIVE "
                              f"(mask={'ok' if person_mask is not None else 'NONE'}, "
                              f"bg={'ok' if st['background'] is not None else 'NONE'})")
                    # Rising edge for this effect → fire its assigned sound
                    effect_sounds = st.get("effect_sounds", {})
                    sound_name = effect_sounds.get(effect_name)
                    if sound_name:
                        self.effect_sound_triggered.emit(effect_name)
                if active:
                    self._was_active.add(effect_name)
                else:
                    self._was_active.discard(effect_name)
            except Exception as exc:  # pragma: no cover - keep studio running
                self._log(f"Effect '{effect_name}' error: {exc}")

        # --- background capture state machine ---
        preview_frame = out.copy()
        if st["bg_state"] == "countdown":
            remaining = BG_COUNTDOWN_SECONDS - (now - st["bg_phase_start"])
            if remaining > 0:
                self._draw_overlay(preview_frame, f"Step out of frame: {int(np.ceil(remaining))}")
            else:
                st["bg_state"] = "capturing"
                st["bg_frames"] = []
                st["bg_phase_start"] = now
                self._draw_overlay(preview_frame, "Capturing background...")
        elif st["bg_state"] == "capturing":
            st["bg_frames"].append(frame.copy())
            self._draw_overlay(preview_frame,
                               f"Capturing background... {len(st['bg_frames'])}/{BG_CAPTURE_FRAMES}")
            if len(st["bg_frames"]) >= BG_CAPTURE_FRAMES:
                stack = np.stack(st["bg_frames"], axis=0)
                st["background"] = np.median(stack, axis=0).astype(np.uint8)
                st["bg_state"] = "idle"
                st["bg_frames"] = []
                st["bg_status"] = "Background: captured"
                self._log("Background captured (median frame).")

        # On-screen gesture feedback (preview only, not the cam output)
        # Always show FPS; show gesture line only when a gesture is detected
        fps_val = st.get("actual_fps", st["fps"])
        lines = [f"FPS: {fps_val:.1f}"]
        if st["last_detected_gesture"]:
            active_bindings = [
                g for g in gesture_list
                if bindings.get(g, {}).get("effect", "(None)") != "(None)"
                and bindings.get(g, {}).get("effect", "(None)") in loader.instances
            ]
            tag = st["last_detected_gesture"]
            if st["last_detected_gesture"] in active_bindings:
                tag += " → EFFECT ACTIVE" if gesture_state.get(
                    st["last_detected_gesture"], {}).get("pressed", False) else " → bound"
            lines.append(f"Gesture: {tag}")
        if bool(st.get("air_draw_enabled", False)):
            mode = str(st.get("air_draw_mode", "draw"))
            lines.append(f"AirDraw: {mode} ({'pinch' if st.get('air_draw_pinching') else ('erase' if st.get('air_draw_erasing') else 'idle')})")
        self._draw_top_left_overlay(preview_frame, lines)

        # Air draw overlay (preview + virtual camera output)
        try:
            self._render_air_draw(out, st)
            self._render_air_draw(preview_frame, st)
        except Exception:
            pass

        # Trash badges at the top-left corner of each visible PNG (preview only).
        add_eff = loader.instances.get("add_png") or loader.instances.get("transform_png")
        st["trash_badges"] = self._draw_add_png_trash_badges(preview_frame, add_eff)
        # Resize box + corner handles for the selected Add PNG (preview only).
        if add_eff is not None and (
                st["forced_effects"].get("add_png", False)
                or st["forced_effects"].get("transform_png", False)):
            st["png_handles"] = self._draw_add_png_selection(
                preview_frame, add_eff, st.get("selected_add_png_id"))
        else:
            st["png_handles"] = []
        # Resize box + corner handles for the active Text Overlay (preview only).
        txt_eff = loader.instances.get("text_overlay")
        if txt_eff is not None and bool(st["forced_effects"].get("text_overlay", False)):
            st["text_bbox"], st["text_handles"] = self._draw_text_overlay_handles(
                preview_frame, txt_eff)
        else:
            st["text_bbox"] = None
            st["text_handles"] = []

        # --- virtual cam output (RGB) — clean, no UI overlays, no keying ---
        if cam is not None:
            try:
                # Resize output to match virtual camera resolution if needed
                vcam_w, vcam_h = cam.width, cam.height
                if out.shape[1] != vcam_w or out.shape[0] != vcam_h:
                    out_vcam = cv2.resize(out, (vcam_w, vcam_h), interpolation=cv2.INTER_LINEAR)
                else:
                    out_vcam = out
                cam.send(cv2.cvtColor(out_vcam, cv2.COLOR_BGR2RGB))
            except Exception as exc:
                self._log(f"Virtual camera send error ({exc}) — disabling vcam")
                try:
                    cam.close()
                except Exception:
                    pass
                cam = None
                st["vcam"] = None

        # clean output for virtual camera / OBS browser viewer (no UI handles/badges)
        out_clean = out.copy()

        # --- greenscreen selector preview (UI only) ---
        if st.get("selector_mode") == "greenscreen":
            preview_frame = _chromakey(
                preview_frame, st.get("chroma_key_rgb", (0, 255, 0)),
                st.get("chroma_similarity", 0.35))

        with st["frame_lock"]:
            st["latest_preview"] = preview_frame
            st["latest_output"] = out_clean
            st["frame_counter"] += 1

    @staticmethod
    def _person_mask(seg_result, frame_shape=None):
        """Convert ImageSegmenter output to a uint8 person mask (255 = person)."""
        empty = np.zeros(frame_shape or (480, 640), dtype=np.uint8)
        if seg_result is None:
            return empty
        arr = None
        try:
            mask_img = seg_result.category_mask
            if mask_img is not None:
                arr = np.asarray(mask_img.numpy_view())
        except Exception:
            arr = None
        if arr is None:
            try:
                conf_masks = seg_result.confidence_masks
                if conf_masks and len(conf_masks) > 0 and conf_masks[0] is not None:
                    arr = np.asarray(conf_masks[0].numpy_view())
            except Exception:
                arr = None
        if arr is None:
            return empty
        arr = np.squeeze(arr)
        if arr.ndim == 3:
            arr = arr[..., 0]
        if arr.ndim != 2:
            return empty
        h, w = arr.shape
        if h == 0 or w == 0:
            return empty
        corners = [arr[0, 0], arr[0, w - 1], arr[h - 1, 0], arr[h - 1, w - 1]]
        center = arr[h // 2, w // 2]
        if np.mean(corners) > 0.5 and center < 0.5:
            arr = 1.0 - arr
        person_mask = (arr > 0.5).astype(np.uint8) * 255
        person_mask = cv2.GaussianBlur(person_mask, (0, 0), 8)
        return person_mask

    @staticmethod
    def _draw_add_png_trash_badges(frame, add_eff):
        """Draw a small trash icon at the top-left of every visible Add PNG.

        Returns a list of (x0, y0, x1, y1, item_id) rects in frame coords for
        click hit-testing on the preview label (UI-only; never sent to vcam).
        """
        if add_eff is None or not hasattr(add_eff, "snapshot"):
            return []
        h, w = frame.shape[:2]
        badge = max(18, min(36, int(w * 0.04)))
        badges = []
        for item in add_eff.snapshot():
            if float(item.get("alpha", 0.0)) <= 0.05:
                continue
            p = item.get("placement")
            if not p:
                continue
            tx, ty, tw, th = p
            x0 = max(0, int(round(tx)))
            y0 = max(0, int(round(ty)))
            x1 = min(w, x0 + badge)
            y1 = min(h, y0 + badge)
            if x1 <= x0 or y1 <= y0:
                continue
            # Dark badge with light border
            cv2.rectangle(frame, (x0, y0), (x1 - 1, y1 - 1), (20, 20, 20), -1)
            cv2.rectangle(frame, (x0, y0), (x1 - 1, y1 - 1), (230, 230, 230), 1)
            # Simple trash-can glyph: lid, handle, body, two ribs
            bx0, by0 = x0 + max(3, badge // 5), y0 + max(4, badge // 5)
            bx1, by1 = x1 - 1 - max(3, badge // 5), y1 - 1 - max(3, badge // 5)
            if bx1 > bx0 + 4 and by1 > by0 + 6:
                lid_y = by0 + max(2, (by1 - by0) // 5)
                cv2.line(frame, (bx0, lid_y), (bx1, lid_y), (240, 240, 240), 1, cv2.LINE_AA)
                mx = (bx0 + bx1) // 2
                cv2.line(frame, (mx - 1, by0), (mx - 1, lid_y), (240, 240, 240), 1, cv2.LINE_AA)
                cv2.line(frame, (mx + 1, by0), (mx + 1, lid_y), (240, 240, 240), 1, cv2.LINE_AA)
                body_x0, body_x1 = bx0 + 1, bx1 - 1
                body_y0, body_y1 = lid_y + 1, by1
                cv2.rectangle(frame, (body_x0, body_y0), (body_x1, body_y1), (240, 240, 240), 1)
                for frac in (0.35, 0.65):
                    rx = int(round(body_x0 + (body_x1 - body_x0) * frac))
                    cv2.line(frame, (rx, body_y0 + 2), (rx, body_y1 - 2), (240, 240, 240), 1, cv2.LINE_AA)
            badges.append((x0, y0, x1, y1, item.get("id")))
        return badges

    @staticmethod
    def _draw_add_png_selection(frame, add_eff, selected_id=None):
        """Draw a border + 4 corner resize handles around the selected Add PNG.

        Returns ``[(x0, y0, x1, y1, corner, item_id)]`` hit rects in frame
        coords for click hit-testing on the preview label. Preview-only; never
        sent to the virtual camera.
        """
        if add_eff is None or not hasattr(add_eff, "snapshot"):
            return []
        item = None
        for it in add_eff.snapshot():
            if it.get("id") == selected_id:
                item = it
                break
        if item is None or float(item.get("alpha", 0.0)) <= 0.05:
            return []
        p = item.get("placement")
        if not p:
            return []
        h, w = frame.shape[:2]
        tx, ty, tw, th = p
        x0, y0 = max(0, int(round(tx))), max(0, int(round(ty)))
        x1, y1 = min(w, int(round(tx + tw))), min(h, int(round(ty + th)))
        if x1 <= x0 or y1 <= y0:
            return []
        color = (255, 215, 135)  # BGR: warm cyan/gold accent
        cv2.rectangle(frame, (x0, y0), (x1 - 1, y1 - 1), color, 1)
        r = max(5, min(10, int(w * 0.012)))
        # Skip any corner covered by a PNG's trash badge (trash wins there).
        badge = max(18, min(36, int(w * 0.04)))
        badges = []
        for it in add_eff.snapshot():
            if float(it.get("alpha", 0.0)) <= 0.05:
                continue
            p2 = it.get("placement")
            if not p2:
                continue
            bx0, by0 = max(0, int(round(p2[0]))), max(0, int(round(p2[1])))
            badges.append((bx0, by0, min(w, bx0 + badge), min(h, by0 + badge)))
        handles = []
        item_id = item.get("id")
        for name, hx, hy in (("tl", x0, y0), ("tr", x1 - 1, y0),
                             ("bl", x0, y1 - 1), ("br", x1 - 1, y1 - 1)):
            if any(bx0 <= hx <= bx1 and by0 <= hy <= by1
                   for bx0, by0, bx1, by1 in badges):
                continue
            cv2.rectangle(frame, (hx - r, hy - r), (hx + r, hy + r), (20, 20, 20), -1)
            cv2.rectangle(frame, (hx - r, hy - r), (hx + r, hy + r), color, 1)
            cv2.line(frame, (hx - 2, hy - 2), (hx + 2, hy + 2), color, 1, cv2.LINE_AA)
            handles.append((hx - r - 4, hy - r - 4, hx + r + 4, hy + r + 4, name, item_id))
        return handles

    @staticmethod
    def _draw_text_overlay_handles(frame, txt_eff):
        """Draw a selection box + 4 corner resize handles around overlay text.

        Returns ``(bbox, handles)`` where ``bbox`` is ``(x0,y0,x1,y1)`` in frame
        coords (clipped) and ``handles`` is a list of
        ``(x0, y0, x1, y1, corner_name)`` hit rects for the preview label.
        Preview-only; never sent to the virtual camera.
        """
        bbox = getattr(txt_eff, "text_bbox", None)
        if not bbox:
            return None, []
        h, w = frame.shape[:2]
        x0, y0 = max(0, int(round(bbox[0]))), max(0, int(round(bbox[1])))
        x1, y1 = min(w, int(round(bbox[2]))), min(h, int(round(bbox[3])))
        if x1 <= x0 or y1 <= y0:
            return None, []
        cv2.rectangle(frame, (x0, y0), (x1 - 1, y1 - 1), (210, 210, 255), 1)
        r = max(5, min(10, int(w * 0.012)))
        handles = []
        for name, hx, hy in (("tl", x0, y0), ("tr", x1 - 1, y0),
                             ("bl", x0, y1 - 1), ("br", x1 - 1, y1 - 1)):
            cv2.rectangle(frame, (hx - r, hy - r), (hx + r, hy + r), (20, 20, 20), -1)
            cv2.rectangle(frame, (hx - r, hy - r), (hx + r, hy + r), (255, 255, 255), 1)
            cv2.line(frame, (hx - 2, hy - 2), (hx + 2, hy + 2), (255, 255, 255), 1, cv2.LINE_AA)
            handles.append((hx - r - 4, hy - r - 4, hx + r + 4, hy + r + 4, name))
        return (x0, y0, x1, y1), handles

    @staticmethod
    def _draw_overlay(frame, text):
        """Draw a centered status overlay on a BGR frame (in place)."""
        h, w = frame.shape[:2]
        font = cv2.FONT_HERSHEY_SIMPLEX
        (tw, th), _ = cv2.getTextSize(text, font, 1.0, 2)
        x = (w - tw) // 2
        y = (h + th) // 2
        cv2.rectangle(frame, (x - 10, y - th - 10), (x + tw + 10, y + 10), (0, 0, 0), -1)
        cv2.putText(frame, text, (x, y), font, 1.0, (0, 255, 255), 2, cv2.LINE_AA)

    @staticmethod
    def _draw_top_left_overlay(frame, lines, font_scale=0.5, color=(255, 255, 255), thickness=1, margin=10, line_spacing=4):
        """Draw multiple lines of text at top-left of frame (no background)."""
        if not lines:
            return
        h, w = frame.shape[:2]
        font = cv2.FONT_HERSHEY_SIMPLEX
        y = margin
        for text in lines:
            (tw, th), _ = cv2.getTextSize(text, font, font_scale, thickness)
            x = margin
            cv2.putText(frame, text, (x, y + th), font, font_scale, color, thickness, cv2.LINE_AA)
            y += th + line_spacing
