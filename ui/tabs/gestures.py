"""Hand Gestures and Air Draw tabs."""

import cv2
import numpy as np
from PyQt6.QtWidgets import (
    QTableWidgetItem, QComboBox, QSizePolicy,
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QTableWidget, QFrame, QGridLayout, QCheckBox, QButtonGroup, QStackedWidget,
    QSpinBox, QColorDialog, QHeaderView,
)
from PyQt6.QtCore import Qt
from PyQt6.QtGui import (
    QColor,
)

from app.config import (
    TRIGGER_MODES,
)
from engine.gestures import (
    save_bindings, classify_gesture,
)
from ui.common import SegSwitch


class _EnableButton(QPushButton):
    """The "Enable" half of the Enable | Disable switch.

    It behaves like the old checkbox (isChecked / setChecked / toggled), and
    keeps the "Disable" half showing the opposite state.
    """

    def __init__(self, text, partner):
        super().__init__(text)
        self._partner = partner
        self.setCheckable(True)

    def setChecked(self, on):
        super().setChecked(on)
        self._partner.setChecked(not on)

    def nextCheckState(self):
        self.setChecked(True)  # clicking "Enable" again never switches it off


class _GesturePanel(QFrame):
    """The rounded grid background; reports width changes."""

    def __init__(self, on_resize):
        super().__init__()
        self._on_resize = on_resize

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._on_resize(event.size().width())


class GesturesTabMixin:
    @staticmethod
    def _pill(switch):
        """Large full-width capsule for the left-hand column."""
        switch.make_wide()
        switch.setFixedHeight(36)
        for i in range(switch.layout().count()):
            switch.layout().itemAt(i).widget().setFixedHeight(32)
        switch.setStyleSheet(
            "QFrame#seg { border-radius: 18px; } QPushButton { border-radius: 16px; }")

    def _og_build_gestures_tab(self):
        tab = QWidget()
        t = QHBoxLayout(tab)
        t.setContentsMargins(8, 8, 8, 8)
        toggles = QFrame()
        toggles.setObjectName("gside")  # blends into the background
        toggles.setFixedWidth(260)
        toggles.setMaximumHeight(250)  # don't drift apart in a tall panel
        toggles_lay = QVBoxLayout(toggles)
        toggles_lay.setContentsMargins(4, 4, 8, 4)
        toggles_lay.setSpacing(8)
        title = QLabel("Hand controls")
        title.setObjectName("gtitle")
        toggles_lay.addWidget(title)

        disable_btn = QPushButton("Disable")
        disable_btn.setCheckable(True)
        self.gestures_enabled_cb = _EnableButton("Enable", disable_btn)
        enable_switch = SegSwitch((self.gestures_enabled_cb, disable_btn))
        self.gestures_enabled_cb.setChecked(bool(self.settings.get("gestures_enabled", True)))
        disable_btn.setChecked(not self.gestures_enabled_cb.isChecked())
        self.gestures_enabled_cb.toggled.connect(self._on_gestures_enabled_toggled)
        disable_btn.clicked.connect(lambda _c=False: self.gestures_enabled_cb.setChecked(False))
        self._pill(enable_switch)
        toggles_lay.addStretch(1)
        toggles_lay.addWidget(enable_switch)

        t.addWidget(toggles, 0, Qt.AlignmentFlag.AlignTop)
        side = QVBoxLayout()
        t.addLayout(side, 1)

        self.gesture_table = QTableWidget(0, 4)
        self.gesture_table.setHorizontalHeaderLabels(
            ["Gesture", "Effect", "Active", "Mode"])
        hdr = self.gesture_table.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        hdr.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(3, QHeaderView.ResizeMode.Fixed)
        self.gesture_table.setColumnWidth(3, 144)
        self.gesture_table.setMinimumWidth(320)
        self.gesture_table.verticalHeader().setVisible(False)
        hdr.hide()
        self.gesture_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.gesture_views = QStackedWidget()
        self.gesture_views.setObjectName("gviews")
        self.gesture_views.addWidget(self.gesture_table)
        grid_page = _GesturePanel(self._arrange_gesture_cards)
        grid_page.setObjectName("gpanel")
        grid_page.setStyleSheet(
            "QFrame#gpanel { background: #1D1C1D; border: none; border-radius: 28px; }")
        page_lay = QVBoxLayout(grid_page)
        page_lay.setContentsMargins(10, 6, 10, 8)
        self.gesture_grid = QGridLayout()
        self.gesture_grid.setHorizontalSpacing(20)
        self.gesture_grid.setVerticalSpacing(4)
        page_lay.addLayout(self.gesture_grid)
        page_lay.addStretch(1)
        self.gesture_views.addWidget(grid_page)
        side.addWidget(self.gesture_views, 1)

        list_btn, grid_btn = QPushButton("List"), QPushButton("Grid")
        switch = SegSwitch((list_btn, grid_btn))
        group = QButtonGroup(switch)
        for i, btn in enumerate((list_btn, grid_btn)):
            group.addButton(btn)
            btn.clicked.connect(lambda _c=False, n=i: self._set_gesture_view(n))
        self._pill(switch)
        view = 1 if self.settings.get("gesture_view") == "grid" else 0
        (grid_btn if view else list_btn).setChecked(True)
        self.gesture_views.setCurrentIndex(view)
        btn_row = QHBoxLayout()
        save_btn = QPushButton("Save Bindings")
        save_btn.clicked.connect(self._save_bindings)
        reset_btn = QPushButton("Reset to Defaults")
        reset_btn.clicked.connect(self._reset_bindings)
        btn_row.addWidget(save_btn)
        btn_row.addWidget(reset_btn)
        for btn in (save_btn, reset_btn):
            btn.setMinimumHeight(34)
        btn_row.setSpacing(8)
        toggles_lay.addSpacing(6)
        toggles_lay.addLayout(btn_row)
        toggles_lay.addStretch(1)
        toggles_lay.addWidget(switch)  # view switch below Save / Reset
        self._rebuild_gesture_rows()
        return tab

    def _og_build_air_tab(self):
        tab = QWidget()
        t = QVBoxLayout(tab)
        t.setContentsMargins(8, 8, 8, 8)
        toggles = QFrame()
        toggles_lay = QVBoxLayout(toggles)
        toggles_lay.setContentsMargins(10, 8, 10, 8)
        self.air_draw_enabled_cb = QCheckBox("Enable air draw / erase")
        self.air_draw_enabled_cb.setChecked(bool(self.settings.get("air_draw_enabled", False)))
        self.air_draw_enabled_cb.toggled.connect(self._on_air_draw_enabled_toggled)
        toggles_lay.addWidget(self.air_draw_enabled_cb)

        air_mode_row = QHBoxLayout()
        air_mode_row.addWidget(QLabel("Tool:"))
        self.air_draw_draw_btn = QPushButton("Draw")
        self.air_draw_draw_btn.setCheckable(True)
        self.air_draw_draw_btn.setToolTip("Draw mode: pinch thumb+index")
        self.air_draw_erase_btn = QPushButton("Erase")
        self.air_draw_erase_btn.setCheckable(True)
        self.air_draw_erase_btn.setToolTip("Erase mode: closed fist")
        self.air_draw_auto_btn = QPushButton("Auto")
        self.air_draw_auto_btn.setCheckable(True)
        self.air_draw_auto_btn.setToolTip("Auto: pinch to draw, closed fist to erase")
        _am = str(self.settings.get("air_draw_mode", "draw"))
        self.air_draw_draw_btn.setChecked(_am == "draw")
        self.air_draw_erase_btn.setChecked(_am == "erase")
        self.air_draw_auto_btn.setChecked(_am == "auto")
        if _am not in ("draw", "erase", "auto"):
            self.air_draw_draw_btn.setChecked(True)
        self.air_draw_draw_btn.toggled.connect(self._on_air_draw_tool_toggled)
        self.air_draw_erase_btn.toggled.connect(self._on_air_draw_tool_toggled)
        self.air_draw_auto_btn.toggled.connect(self._on_air_draw_tool_toggled)
        tools = (self.air_draw_draw_btn, self.air_draw_erase_btn, self.air_draw_auto_btn)
        group = QButtonGroup(toggles)
        for tool in tools:
            group.addButton(tool)
        air_mode_row.addWidget(SegSwitch(tools))
        air_mode_row.addStretch(1)
        toggles_lay.addLayout(air_mode_row)

        air_row = QHBoxLayout()
        air_row.addWidget(QLabel("Stroke:"))
        self.air_draw_color_btn = QPushButton()
        self.air_draw_color_btn.setFixedWidth(28)
        self.air_draw_color_btn.setToolTip("Pick air draw stroke color (applies to new lines)")
        self._update_air_draw_color_btn()
        self.air_draw_color_btn.clicked.connect(self._on_air_draw_color_picked)
        air_row.addWidget(self.air_draw_color_btn)
        air_row.addWidget(QLabel("Thickness:"))
        self.air_draw_thickness_spin = QSpinBox()
        self.air_draw_thickness_spin.setRange(1, 80)
        self.air_draw_thickness_spin.setValue(max(1, int(self.settings.get("air_draw_thickness", 4))))
        self.air_draw_thickness_spin.setToolTip("Thickness in px (draw stroke for new lines / eraser size)")
        self.air_draw_thickness_spin.valueChanged.connect(self._on_air_draw_thickness_changed)
        air_row.addWidget(self.air_draw_thickness_spin)
        clear_air_btn = QPushButton("Clear Drawing")
        clear_air_btn.clicked.connect(self._clear_air_drawing)
        air_row.addWidget(clear_air_btn)
        air_row.addStretch(1)
        toggles_lay.addLayout(air_row)

        hint = QLabel("Tip: only one tool can be on at a time. Toggle Air draw / erase on to use it.")
        hint.setWordWrap(True)
        toggles_lay.addWidget(hint)
        t.addWidget(toggles)
        t.addStretch(1)
        return tab

    @staticmethod
    def _pretty_name(name: str) -> str:
        """'open_palm' -> 'Open Palm' (display only)."""
        words = str(name).replace("_", " ").replace("-", " ").split()
        return " ".join("OK" if w == "ok" else w[:1].upper() + w[1:] for w in words)

    def _set_gesture_view(self, index: int):
        self.settings["gesture_view"] = "grid" if index else "list"
        self._save_settings()
        self._rebuild_gesture_rows()  # so both views show the same choices
        self.gesture_views.setCurrentIndex(index)

    @staticmethod
    def _paint_gesture_card(card, active: bool):
        if card.property("active") == active:
            return
        card.setProperty("active", active)
        background, border = ("#1E3328", "#2C5440") if active else ("transparent", "transparent")
        card.setStyleSheet(
            f"QFrame#gcard {{ background: {background}; border: 1px solid {border}; "
            "border-radius: 22px; }")

    def _set_binding(self, gesture, effect=None, mode=None):
        b = self.bindings.setdefault(gesture, {})
        if effect is not None:
            b["effect"] = effect
            # Effect-level sound assignment lives in effect_sounds; sync
            # bindings so gesture rows stay consistent.
            self._set_effect_sound(effect, b.get("sound"))
        if mode is not None:
            b["mode"] = mode

    def _save_bindings(self):
        data = {
            "version": 1,
            "bindings": self.bindings,
            "gestures": self.gesture_list,
            "trigger_modes": list(TRIGGER_MODES),
        }
        try:
            save_bindings(data)
            self.bindings_data = data
            self._log("Bindings saved to gestures.json")
        except Exception as exc:
            self._warn_popup("Save failed", str(exc))

    def _reset_bindings(self):
        for g in self.gesture_list:
            self.bindings[g] = {"effect": "(None)", "mode": "hold", "sound": None}
        self._rebuild_gesture_rows()
        self._rebuild_effect_sound_rows()
        self._log("Bindings reset to defaults")

    def _air_draw_erase_at(self, st, pt, radius):
        if pt is None:
            return
        r2 = float(radius) * float(radius)
        new_strokes = []
        for stroke in (st.get("air_draw_strokes") or []):
            if isinstance(stroke, dict):
                pts = list(stroke.get("points") or [])
                meta = {k: v for k, v in stroke.items() if k != "points"}
            else:
                pts = list(stroke or [])
                meta = {"color": (255, 255, 255), "thickness": 4}
            if not pts:
                continue
            chunk = []
            for x, y in pts:
                dx = float(x - pt[0]); dy = float(y - pt[1])
                if (dx * dx + dy * dy) <= r2:
                    if len(chunk) >= 2:
                        ns = dict(meta); ns["points"] = chunk; new_strokes.append(ns)
                    chunk = []
                else:
                    chunk.append((int(x), int(y)))
            if len(chunk) >= 2:
                ns = dict(meta); ns["points"] = chunk; new_strokes.append(ns)
        st["air_draw_strokes"] = new_strokes

    def _update_air_draw(self, st, hands, frame_shape):
        h, w = frame_shape[:2]
        pinching = False
        erasing = False
        pt = None
        mode = str(st.get("air_draw_mode", "draw"))
        if hands:
            lm = hands[0]
            def xy(i):
                p = lm[i]; return float(p.x), float(p.y)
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

        was_pinch = bool(st.get("air_draw_pinching", False))
        cur = st.get("air_draw_current")
        if not isinstance(cur, dict):
            cur = None

        if was_pinch and not pinching:
            if isinstance(cur, dict) and len(cur.get("points") or []) >= 2:
                st.setdefault("air_draw_strokes", []).append(cur)
            cur = None
        if ((mode not in ("draw", "auto")) or erasing) and isinstance(cur, dict):
            if len(cur.get("points") or []) >= 2:
                st.setdefault("air_draw_strokes", []).append(cur)
            cur = None
        st["air_draw_mode"] = mode

        if mode in ("draw", "auto") and pinching and pt is not None:
            if not was_pinch or cur is None:
                cur = {"color": tuple(st.get("air_draw_color", (255, 255, 255))),
                       "thickness": max(1, int(st.get("air_draw_thickness", 4))),
                       "points": [pt]}
            else:
                pts = cur.get("points") or []
                if pts:
                    lx, ly = pts[-1]
                    if abs(pt[0] - lx) + abs(pt[1] - ly) >= 1:
                        pts.append(pt)
                else:
                    pts = [pt]
                cur["points"] = pts
            st["air_draw_current"] = cur
        elif mode in ("erase", "auto") and erasing and pt is not None:
            self._air_draw_erase_at(st, pt, max(1, int(st.get("air_draw_thickness", 4))))
            st["air_draw_current"] = None
        else:
            st["air_draw_current"] = cur

        st["air_draw_last"] = pt
        st["air_draw_pinching"] = bool(pinching and mode in ("draw", "auto"))
        st["air_draw_erasing"] = bool(erasing and mode in ("erase", "auto"))

    def _render_air_draw(self, frame, st):
        if not bool(st.get("air_draw_enabled", False)):
            return
        def _draw_stroke(stroke):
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
        for stroke in (st.get("air_draw_strokes") or []):
            _draw_stroke(stroke)
        cur = st.get("air_draw_current")
        if cur:
            _draw_stroke(cur)
        pt = st.get("air_draw_last")
        if pt is not None:
            mode = str(st.get("air_draw_mode", "draw"))
            if mode == "erase":
                if st.get("air_draw_erasing"):
                    r = max(1, int(st.get("air_draw_thickness", 4)))
                    cv2.circle(frame, tuple(pt), r, (0, 0, 255), 2, cv2.LINE_AA)
                    cv2.circle(frame, tuple(pt), 3, (0, 0, 255), -1, cv2.LINE_AA)
                else:
                    # show a small red dot cursor in erase mode when not fist-ing
                    cv2.circle(frame, tuple(pt), 6, (0, 0, 255), 1, cv2.LINE_AA)
            elif mode == "auto":
                if st.get("air_draw_erasing"):
                    r = max(1, int(st.get("air_draw_thickness", 4)))
                    cv2.circle(frame, tuple(pt), r, (0, 0, 255), 2, cv2.LINE_AA)
                    cv2.circle(frame, tuple(pt), 3, (0, 0, 255), -1, cv2.LINE_AA)
                elif st.get("air_draw_pinching"):
                    cv2.circle(frame, tuple(pt), 10, (0, 0, 0), 1, cv2.LINE_AA)
                    cv2.circle(frame, tuple(pt), 4, (0, 255, 0), -1, cv2.LINE_AA)
                else:
                    cv2.circle(frame, tuple(pt), 10, (0, 0, 0), 1, cv2.LINE_AA)
                    cv2.circle(frame, tuple(pt), 3, (120, 120, 120), -1, cv2.LINE_AA)
            else:
                if st.get("air_draw_pinching"):
                    cv2.circle(frame, tuple(pt), 10, (0, 0, 0), 1, cv2.LINE_AA)
                    cv2.circle(frame, tuple(pt), 4, (0, 255, 0), -1, cv2.LINE_AA)
                else:
                    cv2.circle(frame, tuple(pt), 10, (0, 0, 0), 1, cv2.LINE_AA)

    def _on_gestures_enabled_toggled(self, checked):
        enabled = bool(checked)
        self.settings["gestures_enabled"] = enabled
        self.state["gestures_enabled"] = enabled
        if not enabled:
            self.state["last_detected_gesture"] = None
            self.state["gesture_status"] = "Hand: gestures disabled"
            for _g, s in self.state.get("gesture_state", {}).items():
                s["pressed"] = False
                s["just_pressed"] = False
                s["release_start"] = None
                s["hold_start"] = None
            for g in list(self.state.get("effect_toggles", {}).keys()):
                self.state["effect_toggles"][g] = False
        self._save_settings()

    def _on_air_draw_enabled_toggled(self, checked):
        enabled = bool(checked)
        self.settings["air_draw_enabled"] = enabled
        self.state["air_draw_enabled"] = enabled
        if not enabled:
            cur = self.state.get("air_draw_current")
            if isinstance(cur, dict) and len(cur.get("points") or []) >= 2:
                self.state.setdefault("air_draw_strokes", []).append(cur)
            self.state["air_draw_current"] = None
            self.state["air_draw_pinching"] = False
            self.state["air_draw_erasing"] = False
            self.state["air_draw_last"] = None
        self._save_settings()
        self._log(f"Air draw/erase: {'ON' if enabled else 'OFF'} (mode={self.state.get('air_draw_mode','draw')})")

    def _clear_air_drawing(self):
        self.state["air_draw_strokes"] = []
        self.state["air_draw_current"] = None
        self.state["air_draw_pinching"] = False
        self.state["air_draw_erasing"] = False
        self.state["air_draw_last"] = None

    def _update_air_draw_color_btn(self):
        rgb = self.settings.get("air_draw_color", (255, 255, 255))
        try:
            r, g, b = [int(x) for x in rgb]
        except Exception:
            r, g, b = 255, 255, 255
        if hasattr(self, "air_draw_color_btn"):
            self.air_draw_color_btn.setStyleSheet(
                f"background-color: rgb({r},{g},{b}); border: 1px solid #666; border-radius: 3px;")

    def _on_air_draw_color_picked(self):
        rgb = self.settings.get("air_draw_color", (255, 255, 255))
        try:
            r, g, b = [int(x) for x in rgb]
        except Exception:
            r, g, b = 255, 255, 255
        color = QColorDialog.getColor(QColor(r, g, b), self, "Pick air draw color")
        if not color.isValid():
            return
        new_rgb = (color.red(), color.green(), color.blue())
        self.settings["air_draw_color"] = list(new_rgb)
        self.state["air_draw_color"] = new_rgb
        self._update_air_draw_color_btn()
        self._save_settings()

    def _on_air_draw_thickness_changed(self, value):
        v = max(1, int(value))
        self.settings["air_draw_thickness"] = v
        self.state["air_draw_thickness"] = v
        self._save_settings()

    def _on_air_draw_tool_toggled(self, checked):
        btn = self.sender()
        if not isinstance(btn, QPushButton):
            return
        if not checked:
            return
        if btn is self.air_draw_erase_btn:
            mode = "erase"
        elif btn is self.air_draw_draw_btn:
            mode = "draw"
        elif hasattr(self, "air_draw_auto_btn") and btn is self.air_draw_auto_btn:
            mode = "auto"
        else:
            return

        for name in ("air_draw_draw_btn", "air_draw_erase_btn", "air_draw_auto_btn"):
            b = getattr(self, name, None)
            if isinstance(b, QPushButton):
                b.blockSignals(True)
                b.setChecked(False)
                b.blockSignals(False)
        btn.blockSignals(True)
        btn.setChecked(True)
        btn.blockSignals(False)

        # selecting a tool also enables air draw
        self.settings["air_draw_mode"] = mode
        self.state["air_draw_mode"] = mode
        self.settings["air_draw_enabled"] = True
        self.state["air_draw_enabled"] = True
        if hasattr(self, "air_draw_enabled_cb"):
            self.air_draw_enabled_cb.blockSignals(True)
            self.air_draw_enabled_cb.setChecked(True)
            self.air_draw_enabled_cb.blockSignals(False)

        cur = self.state.get("air_draw_current")
        if isinstance(cur, dict) and len(cur.get("points") or []) >= 2:
            self.state.setdefault("air_draw_strokes", []).append(cur)
        self.state["air_draw_current"] = None
        self.state["air_draw_pinching"] = False
        self.state["air_draw_erasing"] = False
        self._save_settings()
        self._log(f"Air draw tool: {mode.upper()} (enabled)")

    def _rebuild_gesture_rows(self):
        if not hasattr(self, "gesture_table"):
            return
        self._gesture_status_items = {}
        table = self.gesture_table
        effect_values = ["(None)"] + list(self.effect_names)
        table.setRowCount(0)
        for g in self.gesture_list:
            row = table.rowCount()
            table.insertRow(row)
            binding = self.bindings.get(g, {})
            name_item = QTableWidgetItem(self._pretty_name(g))
            name_item.setToolTip(g)
            name_item.setTextAlignment(
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
            table.setItem(row, 0, name_item)

            modes = sorted(TRIGGER_MODES, key=lambda m: m != "hold")  # Hold on the left
            mode_btns = []
            group = QButtonGroup(table)
            for mode in modes:
                mb = QPushButton(str(mode).capitalize())
                mb.setToolTip(f"{str(mode).capitalize()} trigger for {g}")
                group.addButton(mb)
                mode_btns.append(mb)
            switch = SegSwitch(mode_btns)
            current = binding.get("mode", "hold")
            for mode, mb in zip(modes, mode_btns):
                mb.setChecked(mode == current)
                mb.clicked.connect(
                    lambda _c=False, gg=g, m=mode: self._set_binding(gg, mode=m))
            table.setCellWidget(row, 3, switch)
            table.verticalHeader().setDefaultSectionSize(34)

            effect_cb = QComboBox()
            effect_cb.addItems(effect_values)
            effect_cb.setCurrentText(binding.get("effect", "(None)"))
            effect_cb.setToolTip(f"Effect for {g}")
            effect_cb.currentTextChanged.connect(
                lambda txt, gg=g: self._set_binding(gg, effect=txt))
            table.setCellWidget(row, 1, effect_cb)

            status_item = QTableWidgetItem("○")
            status_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            status_item.setForeground(QColor("#999999"))
            table.setItem(row, 2, status_item)
            self._gesture_status_items[g] = status_item
        self._rebuild_gesture_cards()

    def _rebuild_gesture_cards(self):
        grid = getattr(self, "gesture_grid", None)
        if grid is None:
            return
        while grid.count():
            widget = grid.takeAt(0).widget()
            if widget is not None:
                widget.hide()
                widget.deleteLater()
        self._gesture_cards = {}
        effect_values = ["(None)"] + list(self.effect_names)
        for name in self.gesture_list:
            binding = self.bindings.get(name, {})
            card = QFrame()
            card.setObjectName("gcard")
            lay = QVBoxLayout(card)
            lay.setContentsMargins(10, 6, 10, 6)
            lay.setSpacing(4)
            title = QLabel(self._pretty_name(name))
            title.setToolTip(self._pretty_name(name))
            title.setAlignment(Qt.AlignmentFlag.AlignCenter)
            title.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
            lay.addWidget(title)
            combo = QComboBox()
            combo.addItems(effect_values)
            combo.setCurrentText(binding.get("effect", "(None)"))
            combo.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
            combo.currentTextChanged.connect(
                lambda txt, gg=name: self._set_binding(gg, effect=txt))
            lay.addWidget(combo)
            modes = sorted(TRIGGER_MODES, key=lambda m: m != "hold")  # Hold on the left
            buttons = [QPushButton(str(m).capitalize()) for m in modes]
            switch = SegSwitch(buttons)
            group = QButtonGroup(switch)
            for mode, btn in zip(modes, buttons):
                group.addButton(btn)
                btn.setChecked(mode == binding.get("mode", "hold"))
                btn.clicked.connect(
                    lambda _c=False, gg=name, m=mode: self._set_binding(gg, mode=m))
            switch.make_wide()
            lay.addWidget(switch)
            self._paint_gesture_card(card, False)
            self._gesture_cards[name] = card
        self._gesture_columns = 0  # force a re-layout of the new cards
        self._arrange_gesture_cards(grid.parentWidget().width() if grid.parentWidget() else 700)

    def _arrange_gesture_cards(self, width: int):
        cards = list(getattr(self, "_gesture_cards", {}).values())
        columns = max(2, min(7, width // 150))
        if not cards or columns == getattr(self, "_gesture_columns", 0):
            return
        self._gesture_columns = columns
        grid = self.gesture_grid
        while grid.count():
            grid.takeAt(0)
        for c in range(8):
            grid.setColumnStretch(c, 1 if c < columns else 0)
        for n, card in enumerate(cards):
            grid.addWidget(card, n // columns, n % columns)
