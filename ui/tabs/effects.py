"""Effects tab: camera, quick toggles, background."""

import time

from pipeline import platform as platform_layer
from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QComboBox, QFrame, QGridLayout,
)
from PyQt6.QtCore import Qt

from ui.common import _widget_alive, SegSwitch


class EffectsTabMixin:
    def _og_build_effects_tab(self):
        tab = QWidget()
        t = QVBoxLayout(tab)
        t.setContentsMargins(8, 8, 8, 8)
        t.setSpacing(6)

        cam_box = QFrame()
        cam_lay = QVBoxLayout(cam_box)
        cam_lay.setContentsMargins(10, 8, 10, 8)
        cam_lay.setSpacing(6)
        cam_lay.addWidget(QLabel("Camera / Output"))
        cam_row = QHBoxLayout()
        cam_row.addWidget(QLabel("Input:"))
        self.cam_combo = QComboBox()
        for c in self.available_cameras:
            self.cam_combo.addItem(platform_layer.camera_label(c), c)
        if not self.available_cameras:
            self.cam_combo.addItem("(no cameras found)", -1)
        cam_row.addWidget(self.cam_combo, 1)
        cam_lay.addLayout(cam_row)
        row2 = QHBoxLayout()
        self.start_btn = QPushButton("Start")
        self.start_btn.clicked.connect(self._start)
        self.stop_btn = QPushButton("Stop")
        self.stop_btn.setEnabled(False)
        self.stop_btn.clicked.connect(self._stop)
        row2.addWidget(SegSwitch((self.start_btn, self.stop_btn)))
        row2.addStretch(1)
        self.start_btn.clicked.connect(self._sync_run_switch)
        self.stop_btn.clicked.connect(self._sync_run_switch)
        self.stop_btn.setChecked(True)
        cam_lay.addLayout(row2)
        t.addWidget(cam_box)

        qx = QFrame()
        qx_lay = QVBoxLayout(qx)
        qx_lay.setContentsMargins(10, 8, 10, 8)
        qx_lay.setSpacing(6)
        qx_lay.addWidget(QLabel("Quick Toggles"))
        grid = QGridLayout()
        grid.setSpacing(6)
        names = ("goku_teleport", "face_pixelate", "glitch", "ascii", "text_overlay")
        for n, name in enumerate(names):
            btn = QPushButton(f"{self.TOGGLE_LABELS[name]}: OFF")
            btn.clicked.connect(lambda _c=False, e=name: self._toggle_effect(e))
            grid.addWidget(btn, n // 2, n % 2)
            self._toggle_buttons[name] = btn
        release_btn = QPushButton("Release All")
        release_btn.clicked.connect(self._release_all_effects)
        grid.addWidget(release_btn, len(names) // 2, len(names) % 2)
        qx_lay.addLayout(grid)
        # Pixel block size for Face Pixelate; updates the preview live.
        size_row = QHBoxLayout()
        size_row.addWidget(QLabel("Pixel size:"))
        self.pixel_size_combo = QComboBox()
        self.pixel_size_combo.addItems(["8", "16", "32", "64"])
        self.pixel_size_combo.setCurrentText("32")
        self.pixel_size_combo.currentTextChanged.connect(self._on_pixel_size_changed)
        size_row.addWidget(self.pixel_size_combo)
        size_row.addStretch(1)
        qx_lay.addLayout(size_row)
        t.addWidget(qx)

        bg = QFrame()
        bg_lay = QVBoxLayout(bg)
        bg_lay.addWidget(QLabel("Background"))
        bg_btn = QPushButton("Recapture Background")
        bg_btn.clicked.connect(self._request_bg_capture)
        bg_lay.addWidget(bg_btn)
        _disappear_btn = QPushButton(f"{self.TOGGLE_LABELS['disappear']}: OFF")
        _disappear_btn.setToolTip(
            "Manually hide/show yourself using the captured background. "
            "Independent of Add PNG.")
        _disappear_btn.clicked.connect(
            lambda _c=False: self._toggle_effect("disappear"))
        bg_lay.addWidget(_disappear_btn)
        self._toggle_buttons["disappear"] = _disappear_btn
        # Snapshot of the empty room for Goku/Glitch and Disappear.
        # Fixed box so recapture cannot stretch the panel.
        bg_lay.addWidget(QLabel("Preview:"))
        self.background_preview_label = self._og_make_preview_label()
        bg_lay.addWidget(self.background_preview_label, 0, Qt.AlignmentFlag.AlignHCenter)
        self.background_caption = QLabel("Background: not captured")
        self.background_caption.setWordWrap(True)
        self.background_caption.setAlignment(Qt.AlignmentFlag.AlignHCenter)
        bg_lay.addWidget(self.background_caption)
        self.bg_status_label = QLabel("Background: not captured")
        bg_lay.addWidget(self.bg_status_label)
        t.addWidget(bg)

        t.addStretch(1)
        return tab

    def _on_pixel_size_changed(self, text):
        """Update face_pixelate block size live (not saved to settings)."""
        try:
            size = int(text)
        except ValueError:
            return
        eff = self.loader.instances.get("face_pixelate")
        if eff is not None:
            eff.cell_size = size
        self._log(f"Face pixelate block size set to {size}")

    def _refresh_background_preview(self, img):
        """Repaint the captured-background preview box."""
        label = getattr(self, "background_preview_label", None)
        caption = getattr(self, "background_caption", None)
        if not _widget_alive(label):
            return
        scaled = (self._og_scaled_pixmap(img)
                  if str(self.settings.get("ui_mode", "New")).lower() == "classic"
                  else self._scaled_pixmap(img))
        if img is None:
            label.clear()
            if _widget_alive(caption):
                caption.setText("No background")
            label.setToolTip("No background captured")
            return
        label.setPixmap(scaled)
        text = f"BG {img.shape[1]}x{img.shape[0]}"
        if _widget_alive(caption):
            caption.setText(text)
        label.setToolTip(text)

    def _request_bg_capture(self):
        if self.state["background"] is not None:
            if not self._ask_popup("Recapture?", "Overwrite existing background? (the old one will be gone gone)"):
                return
        self.state["bg_state"] = "countdown"
        self.state["bg_phase_start"] = time.monotonic()
        self._log("Background recapture started (step out of frame).")
