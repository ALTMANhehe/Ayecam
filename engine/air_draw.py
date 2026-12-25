"""Pure air-draw/erase helpers (no Qt, no worker class state).

Contract (shared state keys):
- air_draw_enabled: bool
- air_draw_mode: "draw" | "erase" | "auto"
- air_draw_color: (R, G, B)
- air_draw_thickness: int (px, shared by draw + erase)
- air_draw_strokes: list[stroke]
- air_draw_current: stroke | None
- air_draw_last: (x, y) | None
- air_draw_pinching: bool
- air_draw_erasing: bool

Stroke shape: {"color": (R,G,B), "thickness": int, "points": [(x,y), ...]}
"""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from engine.gestures import classify_gesture


def erase_at(state: dict[str, Any], point: tuple[int, int] | None, radius: int) -> None:
    """Erase stroke points within radius of point (mutates state)."""
    if point is None:
        return
    r2 = float(radius) * float(radius)
    new_strokes = []
    for stroke in (state.get("air_draw_strokes") or []):
        if isinstance(stroke, dict):
            pts = list(stroke.get("points") or [])
            meta = {k: v for k, v in stroke.items() if k != "points"}
        else:
            pts = list(stroke or [])
            meta = {"color": (255, 255, 255), "thickness": 4}
        if not pts:
            continue
        chunk: list[tuple[int, int]] = []
        for x, y in pts:
            dx = float(x - point[0])
            dy = float(y - point[1])
            if (dx * dx + dy * dy) <= r2:
                if len(chunk) >= 2:
                    ns = dict(meta)
                    ns["points"] = chunk
                    new_strokes.append(ns)
                chunk = []
            else:
                chunk.append((int(x), int(y)))
        if len(chunk) >= 2:
            ns = dict(meta)
            ns["points"] = chunk
            new_strokes.append(ns)
    state["air_draw_strokes"] = new_strokes


def update(state: dict[str, Any], hands: list[Any], frame_shape: tuple[int, ...]) -> None:
    """Update air-draw state from detected hands (mutates state)."""
    h, w = frame_shape[:2]
    pinching = False
    erasing = False
    pt = None
    mode = str(state.get("air_draw_mode", "draw"))
    if hands:
        lm = hands[0]

        def xy(i: int) -> tuple[float, float]:
            p = lm[i]
            return float(p.x), float(p.y)

        tx, ty = xy(4)
        ix, iy = xy(8)
        mx = (tx + ix) / 2.0
        my = (ty + iy) / 2.0
        pt = (int(np.clip(mx * w, 0, w - 1)), int(np.clip(my * h, 0, h - 1)))
        xs = [float(p.x) for p in lm]
        ys = [float(p.y) for p in lm]
        scale = max(max(xs) - min(xs), max(ys) - min(ys), 1e-6)
        pinch_dist = (((tx - ix) ** 2 + (ty - iy) ** 2) ** 0.5) / scale
        try:
            fist = (classify_gesture(lm) == "closed_fist")
        except Exception:
            fist = False
        pinch = pinch_dist < 0.15
        if mode == "erase":
            erasing = bool(fist)
        elif mode == "auto":
            # fist takes priority; only treat as pinch when not a fist
            erasing = bool(fist)
            pinching = (not erasing) and bool(pinch)
        else:
            pinching = bool(pinch)

    was_pinch = bool(state.get("air_draw_pinching", False))
    cur = state.get("air_draw_current")
    if not isinstance(cur, dict):
        cur = None

    if was_pinch and not pinching:
        if isinstance(cur, dict) and len(cur.get("points") or []) >= 2:
            state.setdefault("air_draw_strokes", []).append(cur)
        cur = None
    if ((mode not in ("draw", "auto")) or erasing) and isinstance(cur, dict):
        if len(cur.get("points") or []) >= 2:
            state.setdefault("air_draw_strokes", []).append(cur)
        cur = None
    state["air_draw_mode"] = mode

    if mode in ("draw", "auto") and pinching and pt is not None:
        if not was_pinch or cur is None:
            cur = {
                "color": tuple(state.get("air_draw_color", (255, 255, 255))),
                "thickness": max(1, int(state.get("air_draw_thickness", 4))),
                "points": [pt],
            }
        else:
            pts = cur.get("points") or []
            if pts:
                lx, ly = pts[-1]
                if abs(pt[0] - lx) + abs(pt[1] - ly) >= 1:
                    pts.append(pt)
            else:
                pts = [pt]
            cur["points"] = pts
        state["air_draw_current"] = cur
    elif mode in ("erase", "auto") and erasing and pt is not None:
        erase_at(state, pt, max(1, int(state.get("air_draw_thickness", 4))))
        state["air_draw_current"] = None
    else:
        state["air_draw_current"] = cur

    state["air_draw_last"] = pt
    state["air_draw_pinching"] = bool(pinching and mode in ("draw", "auto"))
    state["air_draw_erasing"] = bool(erasing and mode in ("erase", "auto"))


def _draw_stroke(frame: np.ndarray, stroke: Any) -> None:
    if isinstance(stroke, dict):
        pts_list = stroke.get("points") or []
        color = tuple(stroke.get("color", (255, 255, 255)))
        thickness = max(1, int(stroke.get("thickness", 4)))
    else:
        pts_list = list(stroke or [])
        color = (255, 255, 255)
        thickness = 4
    bgr = (int(color[2]), int(color[1]), int(color[0]))
    if len(pts_list) >= 2:
        pts = np.array(pts_list, dtype=np.int32).reshape((-1, 1, 2))
        cv2.polylines(frame, [pts], False, bgr, thickness, cv2.LINE_AA)
    elif len(pts_list) == 1:
        cv2.circle(frame, tuple(pts_list[0]), max(1, thickness // 2), bgr, -1, cv2.LINE_AA)


def render(frame: np.ndarray, state: dict[str, Any]) -> None:
    """Render air-draw strokes/cursor onto frame (mutates frame only)."""
    if not bool(state.get("air_draw_enabled", False)):
        return
    for stroke in (state.get("air_draw_strokes") or []):
        _draw_stroke(frame, stroke)
    cur = state.get("air_draw_current")
    if cur:
        _draw_stroke(frame, cur)
    pt = state.get("air_draw_last")
    if pt is not None:
        mode = str(state.get("air_draw_mode", "draw"))
        if mode == "erase":
            if state.get("air_draw_erasing"):
                r = max(1, int(state.get("air_draw_thickness", 4)))
                cv2.circle(frame, tuple(pt), r, (0, 0, 255), 2, cv2.LINE_AA)
                cv2.circle(frame, tuple(pt), 3, (0, 0, 255), -1, cv2.LINE_AA)
            else:
                # show a small red dot cursor in erase mode when not fist-ing
                cv2.circle(frame, tuple(pt), 6, (0, 0, 255), 1, cv2.LINE_AA)
        elif mode == "auto":
            if state.get("air_draw_erasing"):
                r = max(1, int(state.get("air_draw_thickness", 4)))
                cv2.circle(frame, tuple(pt), r, (0, 0, 255), 2, cv2.LINE_AA)
                cv2.circle(frame, tuple(pt), 3, (0, 0, 255), -1, cv2.LINE_AA)
            elif state.get("air_draw_pinching"):
                cv2.circle(frame, tuple(pt), 10, (0, 0, 0), 1, cv2.LINE_AA)
                cv2.circle(frame, tuple(pt), 4, (0, 255, 0), -1, cv2.LINE_AA)
            else:
                cv2.circle(frame, tuple(pt), 10, (0, 0, 0), 1, cv2.LINE_AA)
                cv2.circle(frame, tuple(pt), 3, (120, 120, 120), -1, cv2.LINE_AA)
        else:
            if state.get("air_draw_pinching"):
                cv2.circle(frame, tuple(pt), 10, (0, 0, 0), 1, cv2.LINE_AA)
                cv2.circle(frame, tuple(pt), 4, (0, 255, 0), -1, cv2.LINE_AA)
            else:
                cv2.circle(frame, tuple(pt), 10, (0, 0, 0), 1, cv2.LINE_AA)
