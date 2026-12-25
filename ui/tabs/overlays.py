"""Face, Full, Custom and Text overlay tabs, plus Uploaded images."""

import os
import sys
from pathlib import Path
import cv2
import numpy as np
from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QComboBox, QLineEdit, QFileDialog, QFrame, QListWidget, QListWidgetItem,
    QScrollArea, QCheckBox, QDoubleSpinBox, QSpinBox, QSlider,
    QColorDialog,
)
from PyQt6.QtGui import (
    QIcon, QImage, QPixmap, QColor,
)
from PyQt6.QtCore import Qt, QSize

from app.config import (
    EFFECTS_DIR,
)

if str(EFFECTS_DIR) not in sys.path:
    sys.path.insert(0, str(EFFECTS_DIR))
try:
    from engine.effects import text_overlay as text_overlay_fonts
except Exception:  # pragma: no cover - font dropdown falls back to "(Default)"
    text_overlay_fonts = None

from ui.common import _widget_alive


class OverlaysTabMixin:
    def _og_build_uploaded_tab(self):
        tab = QWidget()
        t = QVBoxLayout(tab)
        t.setContentsMargins(8, 8, 8, 8)
        upload = QPushButton("Upload Images")
        upload.clicked.connect(self._upload_images)
        t.addWidget(upload)
        self.upload_list = QListWidget()
        self.upload_list.setViewMode(QListWidget.ViewMode.IconMode)
        self.upload_list.setResizeMode(QListWidget.ResizeMode.Adjust)
        self.upload_list.setMovement(QListWidget.Movement.Static)
        self.upload_list.setIconSize(QSize(80, 80))
        self.upload_list.setSpacing(6)
        self.upload_list.setMinimumHeight(140)
        self.upload_list.itemDoubleClicked.connect(
            lambda item: self._set_transform_image(item.data(Qt.ItemDataRole.UserRole)))
        t.addWidget(self.upload_list, 1)
        for text, action in (("Use as PNG", self._set_transform_image),
                             ("Use as Overlay", self._set_overlay_image),
                             ("Remove from list", self._forget_upload)):
            btn = QPushButton(text)
            btn.clicked.connect(lambda _c=False, fn=action: self._with_upload(fn))
            t.addWidget(btn)
        saved = [self.settings.get("overlay_image_path")]
        saved += [p.get("path") for p in self.settings.get("add_pngs", []) if isinstance(p, dict)]
        saved += list(self.settings.get("uploads", []))
        for path in saved:
            if isinstance(path, str) and os.path.isfile(path):
                self._show_upload(path)
        return tab

    def _upload_images(self):
        paths, _filt = QFileDialog.getOpenFileNames(
            self, "Upload images", str(Path.home()),
            "Image files (*.png *.jpg *.jpeg *.bmp *.gif);;All files (*)")
        for path in paths:
            self._remember_upload(path)

    def _show_upload(self, path: str):
        items = getattr(self, "upload_list", None)
        if not _widget_alive(items):
            return
        for i in range(items.count()):
            if items.item(i).data(Qt.ItemDataRole.UserRole) == path:
                return
        item = QListWidgetItem(QIcon(path), "")
        item.setData(Qt.ItemDataRole.UserRole, path)
        item.setToolTip(os.path.basename(path))
        items.addItem(item)

    def _remember_upload(self, path: str):
        uploads = self.settings.setdefault("uploads", [])
        if path not in uploads:
            uploads.append(path)
            self._save_settings()
        self._show_upload(path)

    def _with_upload(self, action):
        item = self.upload_list.currentItem()
        if item is not None:
            action(item.data(Qt.ItemDataRole.UserRole))

    def _forget_upload(self, path: str):
        uploads = self.settings.get("uploads", [])
        if path in uploads:
            uploads.remove(path)
            self._save_settings()
        self.upload_list.takeItem(self.upload_list.currentRow())

    @staticmethod
    def _og_split_tab():
        """A tab with options on the left and a preview on the right."""
        tab = QWidget()
        row = QHBoxLayout(tab)
        row.setContentsMargins(8, 8, 8, 8)
        left = QVBoxLayout()
        right = QVBoxLayout()
        row.addLayout(left, 1)
        row.addLayout(right)
        return tab, left, right

    def _og_add_preview(self, right, empty_text):
        label = self._og_make_preview_label()
        label.setFixedSize(240, 150)
        caption = QLabel(empty_text)
        caption.setFixedWidth(240)
        caption.setWordWrap(True)
        caption.setAlignment(Qt.AlignmentFlag.AlignHCenter)
        right.addWidget(label)
        right.addWidget(caption)
        right.addStretch(1)
        return label, caption

    def _og_build_overlay_tab(self, name):
        """Face Overlay / Full Overlay tab. Both use the same overlay image."""
        tab, left, right = self._og_split_tab()
        btn = QPushButton(f"{self.TOGGLE_LABELS[name]}: OFF")
        btn.clicked.connect(lambda _c=False, n=name: self._toggle_effect(n))
        left.addWidget(btn)
        self._toggle_buttons[name] = btn
        pick_btn = QPushButton("Pick Overlay Image")
        pick_btn.clicked.connect(self._pick_overlay_image)
        left.addWidget(pick_btn)
        fade_row = QHBoxLayout()
        fade_row.addWidget(QLabel("Fade seconds:"))
        spin = QDoubleSpinBox()
        spin.setRange(0.0, 10.0)
        spin.setSingleStep(0.1)
        spin.setValue(float(self.settings.get("fade_seconds", 1.0)))
        fade_row.addWidget(spin)
        fade_row.addStretch(1)
        left.addLayout(fade_row)
        left.addStretch(1)
        preview = self._og_add_preview(right, "No overlay image selected")
        if name == "face_overlay":
            self.fade_spin = spin
            spin.valueChanged.connect(self._on_fade_changed)
            self.overlay_preview_label, self.overlay_caption = preview
        else:
            # one shared fade value: keep the two boxes in step
            spin.valueChanged.connect(self.fade_spin.setValue)
            self.fade_spin.valueChanged.connect(spin.setValue)
            self.full_preview_label, self.full_caption = preview
        return tab

    def _og_build_custom_tab(self):
        """Buttons and image list | settings | preview, side by side."""
        tab = QWidget()
        row = QHBoxLayout(tab)
        row.setContentsMargins(8, 8, 8, 8)
        row.setSpacing(10)

        first = QVBoxLayout()
        buttons = QHBoxLayout()
        toggle = QPushButton(f"{self.TOGGLE_LABELS['transform_png']}: OFF")
        toggle.clicked.connect(lambda _c=False: self._toggle_effect("transform_png"))
        self._toggle_buttons["transform_png"] = toggle
        add_btn = QPushButton("Add Image")
        add_btn.clicked.connect(self._pick_transform_image)
        buttons.addWidget(toggle)
        buttons.addWidget(add_btn)
        buttons.addStretch(1)
        first.addLayout(buttons)
        self.add_png_list_container = QWidget()
        self.add_png_list_container.setToolTip("Click a row to edit; drag on preview to move")
        self.add_png_list_layout = QVBoxLayout(self.add_png_list_container)
        self.add_png_list_layout.setContentsMargins(0, 0, 0, 0)
        self.add_png_list_layout.setSpacing(4)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setWidget(self.add_png_list_container)
        scroll.setMinimumHeight(60)
        first.addWidget(scroll, 1)
        row.addLayout(first, 4)

        tx_lay = QVBoxLayout()
        tx_lay.setSpacing(3)
        # Size is per-PNG, so one giant sticker does not bully the rest.
        size_row = QHBoxLayout()
        size_row.addWidget(QLabel("Size:"))
        self.transform_size_slider = QSlider(Qt.Orientation.Horizontal)
        self.transform_size_slider.setRange(10, 300)
        self.transform_size_slider.setSingleStep(1)
        self.transform_size_slider.setPageStep(10)
        self.transform_size_slider.setValue(100)
        size_row.addWidget(self.transform_size_slider, 1)
        self.transform_size_spin = QSpinBox()
        self.transform_size_spin.setRange(10, 300)
        self.transform_size_spin.setSuffix("%")
        self.transform_size_spin.setValue(100)
        self.transform_size_spin.setFixedWidth(72)
        size_row.addWidget(self.transform_size_spin)
        tx_lay.addLayout(size_row)
        self.transform_size_slider.valueChanged.connect(self._on_transform_size_changed)
        self.transform_size_spin.valueChanged.connect(self._on_transform_size_changed)

        # Anchor decides how the PNG sticks to the person (or refuses to).
        anchor_row = QHBoxLayout()
        anchor_row.addWidget(QLabel("Anchor:"))
        self.transform_anchor_combo = QComboBox()
        self.transform_anchor_combo.addItem("Auto", "auto")
        self.transform_anchor_combo.addItem("Bottom (standing)", "bottom")
        self.transform_anchor_combo.addItem("Middle (sitting)", "middle")
        self.transform_anchor_combo.addItem("Off (free placement)", "none")
        self.transform_anchor_combo.currentIndexChanged.connect(self._on_transform_anchor_changed)
        anchor_row.addWidget(self.transform_anchor_combo, 1)
        tx_lay.addLayout(anchor_row)
        self.transform_anchor_label = QLabel("Anchor: no PNG added")
        self.transform_anchor_label.setWordWrap(True)
        tx_lay.addWidget(self.transform_anchor_label)

        # Nudge the selected PNG by hand when auto-anchor has the wrong idea.
        offset_row = QHBoxLayout()
        offset_row.addWidget(QLabel("X:"))
        self.transform_offset_x_spin = QSpinBox()
        self.transform_offset_x_spin.setRange(-4096, 4096)
        self.transform_offset_x_spin.setSingleStep(10)
        self.transform_offset_x_spin.setValue(0)
        self.transform_offset_x_spin.setFixedWidth(76)
        offset_row.addWidget(self.transform_offset_x_spin)
        offset_row.addWidget(QLabel("Y:"))
        self.transform_offset_y_spin = QSpinBox()
        self.transform_offset_y_spin.setRange(-4096, 4096)
        self.transform_offset_y_spin.setSingleStep(10)
        self.transform_offset_y_spin.setValue(0)
        self.transform_offset_y_spin.setFixedWidth(76)
        offset_row.addWidget(self.transform_offset_y_spin)
        reset_btn = QPushButton("Reset")
        reset_btn.setFixedWidth(60)
        reset_btn.clicked.connect(self._on_transform_offset_reset)
        offset_row.addWidget(reset_btn)
        offset_row.addStretch(1)
        tx_lay.addLayout(offset_row)
        self.transform_offset_x_spin.valueChanged.connect(self._on_transform_offset_changed)
        self.transform_offset_y_spin.valueChanged.connect(self._on_transform_offset_changed)

        # Fade for all Add PNGs; individual ego separate.
        tx_fade_row = QHBoxLayout()
        tx_fade_row.addWidget(QLabel("Fade seconds:"))
        self.transform_fade_spin = QDoubleSpinBox()
        self.transform_fade_spin.setRange(0.0, 10.0)
        self.transform_fade_spin.setSingleStep(0.1)
        self.transform_fade_spin.setValue(float(self.settings.get("add_png_fade_seconds", self.settings.get("transform_fade_seconds", 0.45))))
        self.transform_fade_spin.valueChanged.connect(self._on_transform_fade_changed)
        tx_fade_row.addWidget(self.transform_fade_spin)
        tx_fade_row.addStretch(1)
        tx_lay.addLayout(tx_fade_row)

        tx_lay.addStretch(1)
        row.addLayout(tx_lay, 5)

        right = QVBoxLayout()
        self.transform_preview_label, self.transform_caption = self._og_add_preview(
            right, "No PNGs added")
        row.addLayout(right)
        return tab

    def _og_build_text_tab(self):
        tab = QWidget()
        t = QVBoxLayout(tab)
        t.setContentsMargins(8, 8, 8, 8)
        quick = self._toggle_buttons.get("text_overlay")
        panel = self._build_text_overlay_panel(compact=True)
        if quick is not None:  # keep the Quick Toggles button in step too
            self._extra_toggles = [("text_overlay", quick)]
        # spread the panel over two columns so it fits the short bottom area
        old = panel.layout()
        rest = [old.takeAt(5) for _ in range(old.count() - 5)]
        columns = QHBoxLayout()
        second = QVBoxLayout()
        for item in rest:
            if item.widget() is not None:
                second.addWidget(item.widget())
            else:
                second.addLayout(item.layout())
        second.addStretch(1)
        first = QVBoxLayout()
        while old.count():
            item = old.takeAt(0)
            if item.widget() is not None:
                first.addWidget(item.widget())
            else:
                first.addLayout(item.layout())
        first.addStretch(1)
        columns.addLayout(first, 1)
        columns.addLayout(second, 1)
        old.addLayout(columns)
        t.addWidget(panel)
        t.addStretch(1)
        return tab

    def _build_text_overlay_panel(self, compact: bool = False):
        # Text Overlay: topmost, draggable, and loud if you leave it on.
        txt = QFrame()
        txt_lay = QVBoxLayout(txt)
        txt_lay.addWidget(QLabel("Text Overlay"))
        _txt_btn = QPushButton(f"{self.TOGGLE_LABELS['text_overlay']}: OFF")
        _txt_btn.clicked.connect(
            lambda _c=False: self._toggle_effect("text_overlay"))
        txt_lay.addWidget(_txt_btn)
        self._toggle_buttons["text_overlay"] = _txt_btn
        txt_lay.addWidget(QLabel("Enter text (appears over everything):"))
        self.text_overlay_edit = QLineEdit()
        self.text_overlay_edit.setPlaceholderText("Your text here...")
        self.text_overlay_edit.setText(str(
            self.settings.get("text_overlay_text", "")))
        self.text_overlay_edit.textChanged.connect(self._on_text_overlay_text_changed)
        txt_lay.addWidget(self.text_overlay_edit)

        # Font size, because 4px is a cry for help and 512px is a lifestyle.
        size_row = QHBoxLayout()
        size_row.addWidget(QLabel("Size (px):" if not compact else "Size:"))
        self.text_overlay_size_spin = QSpinBox()
        self.text_overlay_size_spin.setRange(4, 512)
        self.text_overlay_size_spin.setSingleStep(1)
        self.text_overlay_size_spin.setValue(int(
            self.settings.get("text_overlay_size", 32)))
        self.text_overlay_size_spin.setFixedWidth(72 if compact else 90)
        size_row.addWidget(self.text_overlay_size_spin)
        size_row.addStretch(1)
        txt_lay.addLayout(size_row)
        self.text_overlay_size_spin.valueChanged.connect(
            self._on_text_overlay_size_changed)

        # Pick a color with actual contrast, please.

        color_row = QHBoxLayout()
        color_row.addWidget(QLabel("Color:"))
        self.text_overlay_color_btn = QPushButton()
        self.text_overlay_color_btn.setFixedSize(28, 24)
        _c = self.settings.get("text_overlay_color", [255, 255, 255])
        self.text_overlay_color = tuple(int(v) for v in _c)
        self.text_overlay_color_btn.setStyleSheet(
            f"background-color: rgb({self.text_overlay_color[0]},"
            f"{self.text_overlay_color[1]},{self.text_overlay_color[2]});")
        color_row.addWidget(self.text_overlay_color_btn)
        color_row.addWidget(QLabel("click to pick"))
        color_row.addStretch(1)
        txt_lay.addLayout(color_row)
        self.text_overlay_color_btn.clicked.connect(
            self._on_text_overlay_color_picked)

        # Font family and the usual typography suspects.
        font_row = QHBoxLayout()
        font_row.addWidget(QLabel("Font:"))
        self.text_overlay_font_combo = QComboBox()
        self.text_overlay_font_combo.setToolTip(
            "Choose an installed font; drag a corner of the text box on the "
            "preview to resize the text.")
        self.text_overlay_font_combo.addItem("(Default)", "")
        _installed_fonts = (text_overlay_fonts.available_fonts()
                            if text_overlay_fonts is not None else [])
        for _fam in _installed_fonts:
            self.text_overlay_font_combo.addItem(_fam, _fam)
        _saved_font = str(self.settings.get("text_overlay_font", ""))
        _font_idx = self.text_overlay_font_combo.findData(_saved_font)
        if _font_idx < 0:
            _font_idx = 0
            self.settings["text_overlay_font"] = ""
        self.text_overlay_font_combo.setCurrentIndex(_font_idx)
        self.text_overlay_font_combo.currentIndexChanged.connect(
            self._on_text_overlay_font_selected)
        font_row.addWidget(self.text_overlay_font_combo, 1)
        flags_row = QHBoxLayout() if compact else font_row
        if compact:
            txt_lay.addLayout(flags_row)
        self.text_overlay_bold_cb = QCheckBox("Bold")
        self.text_overlay_bold_cb.setChecked(bool(
            self.settings.get("text_overlay_bold", False)))
        self.text_overlay_bold_cb.stateChanged.connect(
            self._on_text_overlay_bold_changed)
        flags_row.addWidget(self.text_overlay_bold_cb)
        self.text_overlay_italic_cb = QCheckBox("Italic")
        self.text_overlay_italic_cb.setChecked(bool(
            self.settings.get("text_overlay_italic", False)))
        self.text_overlay_italic_cb.stateChanged.connect(
            self._on_text_overlay_italic_changed)
        flags_row.addWidget(self.text_overlay_italic_cb)
        self.text_overlay_shadow_cb = QCheckBox("Shadow")
        self.text_overlay_shadow_cb.setChecked(bool(
            self.settings.get("text_overlay_shadow", False)))
        self.text_overlay_shadow_cb.stateChanged.connect(
            self._on_text_overlay_shadow_changed)
        flags_row.addWidget(self.text_overlay_shadow_cb)
        flags_row.addStretch(1)
        align_row = QHBoxLayout()
        align_row.addWidget(QLabel("Align:"))
        self.text_overlay_align_combo = QComboBox()
        for label, val in (("Left", "left"), ("Center", "center"), ("Right", "right")):
            self.text_overlay_align_combo.addItem(label, val)
        idx = self.text_overlay_align_combo.findData(
            str(self.settings.get("text_overlay_align", "left")))
        if idx >= 0:
            self.text_overlay_align_combo.setCurrentIndex(idx)
        self.text_overlay_align_combo.currentIndexChanged.connect(
            self._on_text_overlay_align_changed)
        align_row.addWidget(self.text_overlay_align_combo)
        align_row.addStretch(1)
        txt_lay.addLayout(align_row)
        txt_lay.addLayout(font_row)

        # Manual drag position: frame pixels, not vibes.
        offset_row = QHBoxLayout()
        x_label = "X:" if compact else "Position X:"
        y_label = "Y:" if compact else "Position Y:"
        spin_w = 68 if compact else 90
        reset_label = "Reset" if compact else "Reset position"
        reset_w = 64 if compact else 100
        offset_row.addWidget(QLabel(x_label))
        self.text_overlay_offset_x_spin = QSpinBox()
        self.text_overlay_offset_x_spin.setRange(-4096, 4096)
        self.text_overlay_offset_x_spin.setSingleStep(10)
        self.text_overlay_offset_x_spin.setValue(int(
            self.settings.get("text_overlay_pos_x", 0)))
        self.text_overlay_offset_x_spin.setFixedWidth(spin_w)
        offset_row.addWidget(self.text_overlay_offset_x_spin)
        offset_row.addWidget(QLabel(y_label))
        self.text_overlay_offset_y_spin = QSpinBox()
        self.text_overlay_offset_y_spin.setRange(-4096, 4096)
        self.text_overlay_offset_y_spin.setSingleStep(10)
        self.text_overlay_offset_y_spin.setValue(int(
            self.settings.get("text_overlay_pos_y", 0)))
        self.text_overlay_offset_y_spin.setFixedWidth(spin_w)
        offset_row.addWidget(self.text_overlay_offset_y_spin)
        reset_txt_btn = QPushButton(reset_label)
        reset_txt_btn.setFixedWidth(reset_w)
        reset_txt_btn.clicked.connect(self._on_text_overlay_offset_reset)
        offset_row.addWidget(reset_txt_btn)
        offset_row.addStretch(1)
        txt_lay.addLayout(offset_row)
        self.text_overlay_offset_x_spin.valueChanged.connect(
            self._on_text_overlay_offset_changed)
        self.text_overlay_offset_y_spin.valueChanged.connect(
            self._on_text_overlay_offset_changed)

        return txt

    def _og_make_preview_label(self):
        """Fixed-size black preview box for imported images/backgrounds.

        The box never changes size when an image is picked, so picking a
        picture cannot widen the panel or make the effects tab scroll
        sideways. The pixmap is scaled down to fit inside this fixed box.
        """
        label = QLabel()
        label.setFixedSize(280, 220)
        label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        label.setStyleSheet(
            "background-color: #0A090A; color: #838283; border: 1px solid #302E31; "
            "border-radius: 8px;")
        return label

    @staticmethod
    def _og_scaled_pixmap(img: np.ndarray, max_w: int = 276, max_h: int = 216) -> QPixmap:
        """BGR/uint8 numpy image -> QPixmap fitted inside the given box."""
        if img is None:
            return QPixmap()
        if img.ndim == 2:
            rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
        elif img.shape[2] == 4:
            rgb = cv2.cvtColor(img, cv2.COLOR_BGRA2RGB)
        else:
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        if h <= 0 or w <= 0:
            return QPixmap()
        scale = min(max_w / w, max_h / h, 1.0)
        if scale < 1.0:
            rgb = cv2.resize(rgb, (max(1, int(w * scale)), max(1, int(h * scale))),
                             interpolation=cv2.INTER_AREA)
        qimg = QImage(rgb.data, rgb.shape[1], rgb.shape[0],
                      rgb.shape[1] * 3, QImage.Format.Format_RGB888).copy()
        return QPixmap.fromImage(qimg)

    @staticmethod
    def _og_short_display_name(path, limit: int = 32) -> str:
        """Bounded filename for captions so a long name cannot widen the panel."""
        name = os.path.basename(path) if path else "selected image"
        if len(name) <= limit:
            return name
        return name[:limit - 3] + "..."

    def _og_refresh_image_previews(self):
        """Repaint the overlay, transform PNG and background previews."""
        def _show(label, caption, img, path, empty_text):
            if not _widget_alive(label) or not _widget_alive(caption):
                return
            if img is None:
                label.clear()
                caption.setText(empty_text)
                return
            label.setPixmap(self._og_scaled_pixmap(img, label.width() - 4, label.height() - 4))
            size = f"{img.shape[1]}x{img.shape[0]}"
            caption.setText(f"{self._og_short_display_name(path)} ({size})")

        _show(self.overlay_preview_label, self.overlay_caption,
              self._load_image_slot("face_overlay", "overlay_img"),
              self.overlay_path, "No overlay image selected")
        if hasattr(self, "full_preview_label"):
            _show(self.full_preview_label, self.full_caption,
                  self._load_image_slot("full_overlay", "overlay_img"),
                  self.overlay_path, "No overlay image selected")
        selected = self._get_selected_add_png_item()
        if selected is not None and selected.get("img") is not None:
            _show(self.transform_preview_label, self.transform_caption,
                  selected.get("img"), selected.get("path"), "No PNGs added")
            n = len(getattr(self, "add_png_items", []))
            if _widget_alive(self.transform_caption):
                self.transform_caption.setText(
                    f"Selected: {self._og_short_display_name(selected.get('path'))} "
                    f"({selected.get('img').shape[1]}x{selected.get('img').shape[0]})  |  {n} PNG(s)")
        elif _widget_alive(self.transform_preview_label) and _widget_alive(self.transform_caption):
            self.transform_preview_label.clear()
            self.transform_caption.setText("No PNGs added")
        self._refresh_add_png_list_ui()

    def _restore_add_pngs_from_settings(self):
        """Reload the Add PNG list from settings.json (also used when loading a preset)."""
        self.add_png_items = []
        self._selected_add_png_id = None
        eff = self._get_add_png_effect()
        if eff is None or not hasattr(eff, "add_png"):
            return
        try:
            eff.fade_seconds = float(self.settings.get(
                "add_png_fade_seconds", self.settings.get("transform_fade_seconds", 0.45)))
        except (TypeError, ValueError):
            pass
        saved_items = self.settings.get("add_pngs", [])
        if not isinstance(saved_items, list):
            saved_items = []
        for it in saved_items:
            if not isinstance(it, dict):
                continue
            path = it.get("path")
            if not path or not os.path.exists(path):
                continue
            img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
            if img is None:
                continue
            item_id = eff.add_png(path, img=img)
            if not item_id:
                continue
            eff.set_size_scale(max(10, min(300, int(it.get("size_pct", 100)))) / 100.0, item_id=item_id)
            eff.set_anchor_mode(str(it.get("anchor_mode", "auto")), item_id=item_id)
            eff.set_manual_offset(int(it.get("offset_x", 0)), int(it.get("offset_y", 0)), item_id=item_id)
            self.add_png_items.append({"id": item_id, "path": path})
        if self.add_png_items:
            self._selected_add_png_id = self.add_png_items[-1]["id"]
        if hasattr(self, "state") and isinstance(self.state, dict):
            self.state["selected_add_png_id"] = self._selected_add_png_id

    @staticmethod
    def _scaled_pixmap(img: np.ndarray, max_w: int = 116, max_h: int = 86) -> QPixmap:
        """BGR/uint8 numpy image -> QPixmap fitted inside the given box."""
        if img is None:
            return QPixmap()
        if img.ndim == 2:
            rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
        elif img.shape[2] == 4:
            rgb = cv2.cvtColor(img, cv2.COLOR_BGRA2RGB)
        else:
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        if h <= 0 or w <= 0:
            return QPixmap()
        scale = min(max_w / w, max_h / h, 1.0)
        if scale < 1.0:
            rgb = cv2.resize(rgb, (max(1, int(w * scale)), max(1, int(h * scale))),
                             interpolation=cv2.INTER_AREA)
        qimg = QImage(rgb.data, rgb.shape[1], rgb.shape[0],
                      rgb.shape[1] * 3, QImage.Format.Format_RGB888).copy()
        return QPixmap.fromImage(qimg)

    @staticmethod
    def _short_display_name(path, limit: int = 32) -> str:
        """Bounded filename for captions so a long name cannot widen the panel."""
        name = os.path.basename(path) if path else "selected image"
        if len(name) <= limit:
            return name
        return name[:limit - 3] + "..."

    def _refresh_image_previews(self):
        """Refresh overlay preview and Add PNG list/selection preview."""
        if True:  # classic-only UI
            self._og_refresh_image_previews()
            return

        def _show(label, caption, img, path, empty_text):
            if not _widget_alive(label) or not _widget_alive(caption):
                return
            if img is None:
                label.setPixmap(QPixmap())
                label.setText("No image")
                caption.setText(empty_text)
                label.setToolTip(empty_text)
                return
            label.setPixmap(self._scaled_pixmap(img))
            size = f"{img.shape[1]}x{img.shape[0]}"
            text = f"{self._short_display_name(path)} ({size})"
            caption.setText(text)
            label.setToolTip(f"{os.path.basename(path) if path else text} ({size})")

        _show(self.overlay_preview_label, self.overlay_caption,
              self._load_image_slot("face_overlay", "overlay_img"),
              self.overlay_path, "No overlay image selected")

        selected = self._get_selected_add_png_item()
        if selected is not None and selected.get("img") is not None:
            _show(self.transform_preview_label, self.transform_caption,
                  selected.get("img"), selected.get("path"), "No PNGs added")
            n = len(getattr(self, "add_png_items", []))
            if _widget_alive(self.transform_caption):
                self.transform_caption.setText(
                    f"Selected: {self._short_display_name(selected.get('path'))} "
                    f"({selected.get('img').shape[1]}x{selected.get('img').shape[0]})  |  {n} PNG(s)")
        elif _widget_alive(self.transform_preview_label) and _widget_alive(self.transform_caption):
            self.transform_preview_label.setPixmap(QPixmap())
            self.transform_preview_label.setText("No image")
            self.transform_caption.setText("No PNGs added")
        self._refresh_add_png_list_ui()

    def _load_image_slot(self, effect_name: str, attr: str):
        """Return the effect's current image slot, or None."""
        eff = self.loader.instances.get(effect_name)
        if eff is None:
            return None
        return getattr(eff, attr, None)

    def _set_overlay_image(self, path: str, source: str = ""):
        try:
            img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
            if img is None:
                self._log(f"Failed to load image: {path}")
                return
            for eff_name in ("face_overlay", "full_overlay"):
                eff = self.loader.instances.get(eff_name)
                if eff is not None:
                    eff.overlay_img = img
            self.overlay_path = path
            self._remember_upload(path)
            self._refresh_image_previews()
            self._log(f"Overlay image set{source}: {os.path.basename(path)}")
        except Exception as exc:
            self._log(f"Error loading image: {exc}")

    def _pick_overlay_image(self):
        path, _filt = QFileDialog.getOpenFileName(
            self, "Pick overlay image", str(Path.home()),
            "Image files (*.png *.jpg *.jpeg *.bmp *.gif);;All files (*)")
        if path:
            self._set_overlay_image(path)

    def _get_add_png_effect(self):
        return self.loader.instances.get("add_png") or self.loader.instances.get("transform_png")

    def _get_selected_add_png_item(self):
        eff = self._get_add_png_effect()
        item_id = getattr(self, "_selected_add_png_id", None)
        if eff is None or not item_id or not hasattr(eff, "get_png"):
            return None
        return eff.get_png(item_id)

    def _sync_add_png_settings(self, persist=True):
        """Persist current Add PNG list + per-PNG settings."""
        eff = self._get_add_png_effect()
        items = []
        for meta in getattr(self, "add_png_items", []):
            item_id = meta.get("id")
            path = meta.get("path")
            if not item_id or not path or eff is None or not hasattr(eff, "get_png"):
                continue
            it = eff.get_png(item_id)
            if it is None:
                continue
            items.append({
                "path": path,
                "size_pct": int(round(float(it.get("size_scale", 1.0)) * 100)),
                "anchor_mode": str(it.get("anchor_mode", "auto")),
                "offset_x": int(round(float(it.get("manual_offset", (0, 0))[0]))),
                "offset_y": int(round(float(it.get("manual_offset", (0, 0))[1]))),
            })
        self.settings["add_pngs"] = items
        if persist:
            self._save_settings()

    def _select_add_png(self, item_id):
        self._selected_add_png_id = item_id
        if hasattr(self, "state") and isinstance(self.state, dict):
            self.state["selected_add_png_id"] = item_id
        self._refresh_add_png_list_ui()
        self._sync_add_png_controls_from_selection()

    def _sync_add_png_controls_from_selection(self):
        item = self._get_selected_add_png_item()
        # block signals while syncing
        widgets = [
            getattr(self, "transform_size_slider", None),
            getattr(self, "transform_size_spin", None),
            getattr(self, "transform_offset_x_spin", None),
            getattr(self, "transform_offset_y_spin", None),
            getattr(self, "transform_anchor_combo", None),
        ]
        for w in widgets:
            if w is not None:
                w.blockSignals(True)
        try:
            if item is None:
                if getattr(self, "transform_size_slider", None): self.transform_size_slider.setValue(100)
                if getattr(self, "transform_size_spin", None): self.transform_size_spin.setValue(100)
                if getattr(self, "transform_offset_x_spin", None): self.transform_offset_x_spin.setValue(0)
                if getattr(self, "transform_offset_y_spin", None): self.transform_offset_y_spin.setValue(0)
                if getattr(self, "transform_anchor_combo", None):
                    idx = self.transform_anchor_combo.findData("auto")
                    if idx >= 0: self.transform_anchor_combo.setCurrentIndex(idx)
                if getattr(self, "transform_anchor_label", None):
                    self.transform_anchor_label.setText("Anchor: no PNG added")
                return
            pct = max(10, min(300, int(round(float(item.get("size_scale", 1.0)) * 100))))
            if getattr(self, "transform_size_slider", None): self.transform_size_slider.setValue(pct)
            if getattr(self, "transform_size_spin", None): self.transform_size_spin.setValue(pct)
            ox, oy = item.get("manual_offset", (0.0, 0.0))
            if getattr(self, "transform_offset_x_spin", None): self.transform_offset_x_spin.setValue(int(round(float(ox))))
            if getattr(self, "transform_offset_y_spin", None): self.transform_offset_y_spin.setValue(int(round(float(oy))))
            mode = str(item.get("anchor_mode", "auto"))
            if mode not in ("auto", "bottom", "middle", "none"): mode = "auto"
            if getattr(self, "transform_anchor_combo", None):
                idx = self.transform_anchor_combo.findData(mode)
                if idx >= 0: self.transform_anchor_combo.setCurrentIndex(idx)
            if getattr(self, "transform_anchor_label", None):
                self.transform_anchor_label.setText(str(item.get("anchor_status") or "Anchor: ..."))
        finally:
            for w in widgets:
                if w is not None:
                    w.blockSignals(False)

    def _refresh_add_png_list_ui(self):
        container = getattr(self, "add_png_list_container", None)
        layout = getattr(self, "add_png_list_layout", None)
        if container is None or layout is None:
            return
        # clear
        while layout.count():
            child = layout.takeAt(0)
            w = child.widget()
            if w is not None:
                w.deleteLater()
        eff = self._get_add_png_effect()
        items = getattr(self, "add_png_items", [])
        if not items:
            empty = QLabel("No PNGs added yet.")
            empty.setWordWrap(True)
            layout.addWidget(empty)
            return
        for meta in items:
            item_id = meta.get("id")
            path = meta.get("path")
            it = eff.get_png(item_id) if (eff is not None and hasattr(eff, "get_png")) else None
            row = QFrame()
            row_lay = QHBoxLayout(row)
            row_lay.setContentsMargins(4, 4, 4, 4)
            row_lay.setSpacing(8)

            thumb = QLabel()
            thumb.setFixedSize(48, 48)
            thumb.setAlignment(Qt.AlignmentFlag.AlignCenter)
            thumb.setStyleSheet("border: 1px solid #302E31; background: #0A090A;")
            img = it.get("img") if it else None
            if img is not None:
                pix = self._scaled_pixmap(img).scaled(44, 44, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
                thumb.setPixmap(pix)
            else:
                thumb.setText("?")
            row_lay.addWidget(thumb)

            name_btn = QPushButton(self._short_display_name(path))
            name_btn.setCheckable(True)
            name_btn.setChecked(item_id == getattr(self, "_selected_add_png_id", None))
            name_btn.clicked.connect(lambda _c=False, _id=item_id: self._select_add_png(_id))
            name_btn.setMinimumWidth(120)
            row_lay.addWidget(name_btn, 1)

            trash_btn = QPushButton("🗑")
            trash_btn.setToolTip("Remove this PNG")
            trash_btn.setFixedWidth(36)
            trash_btn.clicked.connect(lambda _c=False, _id=item_id: self._remove_add_png(_id))
            self._set_button_icon(trash_btn, "trash")
            row_lay.addWidget(trash_btn)

            # highlight selected
            if item_id == getattr(self, "_selected_add_png_id", None):
                row.setStyleSheet("QFrame { border: 1px solid #888; }")
            layout.addWidget(row)

    def _remove_add_png(self, item_id):
        eff = self._get_add_png_effect()
        if eff is not None and hasattr(eff, "remove_png"):
            eff.remove_png(item_id)
        self.add_png_items = [m for m in getattr(self, "add_png_items", []) if m.get("id") != item_id]
        if getattr(self, "_selected_add_png_id", None) == item_id:
            self._selected_add_png_id = self.add_png_items[-1]["id"] if self.add_png_items else None
            if hasattr(self, "state") and isinstance(self.state, dict):
                self.state["selected_add_png_id"] = self._selected_add_png_id
        self._sync_add_png_settings()
        self._refresh_image_previews()
        self._sync_add_png_controls_from_selection()
        self._log("Removed Add PNG")

    def _set_transform_image(self, path: str, source: str = ""):
        """Add a PNG to the Add PNG list (multi-PNG)."""
        try:
            img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
            if img is None:
                self._log(f"Failed to load PNG: {path}")
                return
            self._remember_upload(path)
            eff = self._get_add_png_effect()
            if eff is None or not hasattr(eff, "add_png"):
                self._log("Add PNG effect not available")
                return
            item_id = eff.add_png(path, img=img)
            if not item_id:
                self._log(f"Failed to add PNG: {path}")
                return
            # default per-PNG settings for newly added item
            eff.set_size_scale(1.0, item_id=item_id)
            eff.set_anchor_mode("auto", item_id=item_id)
            eff.set_manual_offset(0, 0, item_id=item_id)
            self.add_png_items.append({"id": item_id, "path": path})
            self._selected_add_png_id = item_id
            self.transform_path = path
            self._sync_add_png_settings()
            self._refresh_image_previews()
            self._sync_add_png_controls_from_selection()
            self._log(f"Added PNG{source}: {os.path.basename(path)}")
        except Exception as exc:
            self._log(f"Error loading PNG: {exc}")

    def _pick_transform_image(self):
        paths, _filt = QFileDialog.getOpenFileNames(
            self, "Add PNG images", str(Path.home()),
            "Transparent PNG (*.png);;Image files (*.png *.jpg *.jpeg *.bmp *.gif);;All files (*)")
        for path in paths:
            self._set_transform_image(path)

    def _on_transform_size_changed(self, value):
        """Apply selected Add PNG size multiplier (live + saved)."""
        pct = max(10, min(300, int(value)))
        eff = self._get_add_png_effect()
        item_id = getattr(self, "_selected_add_png_id", None)
        if eff is not None and item_id and hasattr(eff, "set_size_scale"):
            eff.set_size_scale(pct / 100.0, item_id=item_id)
        slider = getattr(self, "transform_size_slider", None)
        spin = getattr(self, "transform_size_spin", None)
        for widget in (slider, spin):
            if widget is not None and widget.value() != pct:
                widget.blockSignals(True)
                widget.setValue(pct)
                widget.blockSignals(False)
        self._sync_add_png_settings()
        if item_id:
            self._log(f"Add PNG size set to {pct}%")

    def _on_transform_anchor_changed(self, index):
        """Apply selected Add PNG anchor override (live + saved)."""
        combo = getattr(self, "transform_anchor_combo", None)
        if combo is None:
            return
        mode = combo.itemData(index) if 0 <= index < combo.count() else None
        if mode not in ("auto", "bottom", "middle", "none"):
            mode = "auto"
        eff = self._get_add_png_effect()
        item_id = getattr(self, "_selected_add_png_id", None)
        if eff is not None and item_id and hasattr(eff, "set_anchor_mode"):
            eff.set_anchor_mode(mode, item_id=item_id)
            item = self._get_selected_add_png_item()
            if item is not None:
                if mode == "none":
                    item["anchor_status"] = "Anchor: off (free placement - drag to move/resize)"
                elif mode in ("bottom", "middle"):
                    item["anchor_status"] = f"Anchor: {mode} (manual override)"
                else:
                    item["anchor_status"] = "Anchor: auto"
                label = getattr(self, "transform_anchor_label", None)
                if _widget_alive(label):
                    label.setText(item["anchor_status"])
        self._sync_add_png_settings()
        self._log(f"Add PNG anchor set to {mode}")

    def _on_transform_offset_changed(self, value):
        """Apply manual X/Y offset to selected Add PNG (live + saved)."""
        eff = self._get_add_png_effect()
        item_id = getattr(self, "_selected_add_png_id", None)
        if eff is None or not item_id or not hasattr(eff, "set_manual_offset"):
            return
        x = int(self.transform_offset_x_spin.value())
        y = int(self.transform_offset_y_spin.value())
        eff.set_manual_offset(x, y, item_id=item_id)
        self._sync_add_png_settings()

    def _on_transform_offset_reset(self):
        """Reset manual offset for selected Add PNG to (0, 0)."""
        self.transform_offset_x_spin.blockSignals(True)
        self.transform_offset_y_spin.blockSignals(True)
        self.transform_offset_x_spin.setValue(0)
        self.transform_offset_y_spin.setValue(0)
        self.transform_offset_x_spin.blockSignals(False)
        self.transform_offset_y_spin.blockSignals(False)
        eff = self._get_add_png_effect()
        item_id = getattr(self, "_selected_add_png_id", None)
        if eff is not None and item_id and hasattr(eff, "set_manual_offset"):
            eff.set_manual_offset(0.0, 0.0, item_id=item_id)
            self._sync_add_png_settings()
        self._log("Add PNG position reset to (0, 0)")

    def _on_text_overlay_text_changed(self, text):
        """Update the overlay text live (saved to settings)."""
        eff = self.loader.instances.get("text_overlay")
        if eff is not None:
            eff.set_text(text)
        self.settings["text_overlay_text"] = text
        self._save_settings()
        self._log(f"Text overlay text: {text!r}")

    def _on_text_overlay_size_changed(self, value):
        """Update the overlay font size live (saved to settings)."""
        eff = self.loader.instances.get("text_overlay")
        if eff is not None:
            eff.set_font_size(int(value))
        self.settings["text_overlay_size"] = int(value)
        self._save_settings()

    def _on_text_overlay_color_picked(self):
        """Open a color picker for the overlay text color."""
        eff = self.loader.instances.get("text_overlay")
        initial = QColor(*self.text_overlay_color)
        color = QColorDialog.getColor(initial, self, "Pick text color")
        if not color.isValid():
            return
        self.text_overlay_color = (color.red(), color.green(), color.blue())
        self.text_overlay_color_btn.setStyleSheet(
            f"background-color: rgb({self.text_overlay_color[0]},"
            f"{self.text_overlay_color[1]},{self.text_overlay_color[2]});")
        if eff is not None:
            eff.set_color(*self.text_overlay_color)
        self.settings["text_overlay_color"] = list(self.text_overlay_color)
        self._save_settings()

    def _on_text_overlay_font_selected(self, index):
        """Map the installed-font dropdown selection to a font family name."""
        family = self.text_overlay_font_combo.itemData(index)
        self._on_text_overlay_font_changed(str(family) if family else "")

    def _on_text_overlay_font_changed(self, family):
        """Update the overlay font family live (saved to settings)."""
        eff = self.loader.instances.get("text_overlay")
        if eff is not None:
            eff.set_font_family(family)
        self.settings["text_overlay_font"] = family
        self._save_settings()

    def _on_text_overlay_bold_changed(self, state):
        """Toggle bold on the overlay font (saved to settings)."""
        bold = bool(state)
        eff = self.loader.instances.get("text_overlay")
        if eff is not None:
            eff.set_bold(bold)
        self.settings["text_overlay_bold"] = bold
        self._save_settings()

    def _on_text_overlay_italic_changed(self, state):
        """Toggle italic on the overlay font (saved to settings)."""
        italic = bool(state)
        eff = self.loader.instances.get("text_overlay")
        if eff is not None:
            eff.set_italic(italic)
        self.settings["text_overlay_italic"] = italic
        self._save_settings()

    def _on_text_overlay_shadow_changed(self, state):
        """Toggle drop shadow on the overlay text (saved to settings)."""
        shadow = bool(state)
        eff = self.loader.instances.get("text_overlay")
        if eff is not None:
            eff.set_shadow(shadow)
        self.settings["text_overlay_shadow"] = shadow
        self._save_settings()

    def _on_text_overlay_align_changed(self, index):
        combo = getattr(self, "text_overlay_align_combo", None)
        align = combo.itemData(index) if combo is not None and 0 <= index < combo.count() else None
        if align not in ("left", "center", "right"):
            align = "left"
        eff = self.loader.instances.get("text_overlay")
        if eff is not None and hasattr(eff, "set_align"):
            eff.set_align(align)
        self.settings["text_overlay_align"] = align
        self._save_settings()

    def _on_text_overlay_offset_changed(self, value):
        """Apply a manual X/Y offset to the text overlay (live + saved)."""
        eff = self.loader.instances.get("text_overlay")
        if eff is None or not hasattr(eff, "set_position"):
            return
        x = int(self.text_overlay_offset_x_spin.value())
        y = int(self.text_overlay_offset_y_spin.value())
        eff.set_position(x, y)
        self.settings["text_overlay_pos_x"] = x
        self.settings["text_overlay_pos_y"] = y
        self._save_settings()

    def _on_text_overlay_offset_reset(self):
        """Reset the text overlay position to (0, 0)."""
        self.text_overlay_offset_x_spin.blockSignals(True)
        self.text_overlay_offset_y_spin.blockSignals(True)
        self.text_overlay_offset_x_spin.setValue(0)
        self.text_overlay_offset_y_spin.setValue(0)
        self.text_overlay_offset_x_spin.blockSignals(False)
        self.text_overlay_offset_y_spin.blockSignals(False)
        eff = self.loader.instances.get("text_overlay")
        if eff is not None and hasattr(eff, "set_position"):
            eff.set_position(0.0, 0.0)
            self.settings["text_overlay_pos_x"] = 0
            self.settings["text_overlay_pos_y"] = 0
            self._save_settings()
        self._log("Text overlay position reset to (0, 0)")

    def _preview_pos_to_frame_xy(self, pos):
        """Map a QPointF in preview label coords to original frame coords (x,y) or None."""
        label_size = self.preview_label.size()
        fw, fh = getattr(self, "_last_frame_size", (0, 0))
        if fw <= 0 or fh <= 0 or label_size.width() <= 0 or label_size.height() <= 0:
            return None
        scale = min(label_size.width() / fw, label_size.height() / fh)
        if scale <= 0:
            return None
        disp_w = fw * scale
        disp_h = fh * scale
        off_x = (label_size.width() - disp_w) / 2.0
        off_y = (label_size.height() - disp_h) / 2.0
        x = (pos.x() - off_x) / scale
        y = (pos.y() - off_y) / scale
        if x < 0 or y < 0 or x > fw or y > fh:
            return None
        # Preview may be mirrored for display; map back to frame coordinates.
        if getattr(self, "_preview_mirrored", False):
            x = (fw - 1) - x
        return (x, y)

    def _apply_text_overlay_geometry(self, x, y, size=None):
        """Apply dragged text position/size to the effect, UI spins, and settings."""
        eff = self.loader.instances.get("text_overlay")
        if eff is None:
            return
        if size is not None:
            size = max(4, min(512, int(size)))
            eff.set_font_size(size)
            self.settings["text_overlay_size"] = size
            self.text_overlay_size_spin.blockSignals(True)
            self.text_overlay_size_spin.setValue(size)
            self.text_overlay_size_spin.blockSignals(False)
        eff.set_position(x, y)
        self.settings["text_overlay_pos_x"] = int(round(x))
        self.settings["text_overlay_pos_y"] = int(round(y))
        self.text_overlay_offset_x_spin.blockSignals(True)
        self.text_overlay_offset_y_spin.blockSignals(True)
        self.text_overlay_offset_x_spin.setValue(int(round(x)))
        self.text_overlay_offset_y_spin.setValue(int(round(y)))
        self.text_overlay_offset_x_spin.blockSignals(False)
        self.text_overlay_offset_y_spin.blockSignals(False)
        self._save_settings()

    def _on_fade_changed(self, value):
        self._set_fade(float(value), source="studio")

    def _on_transform_fade_changed(self, value):
        """Apply Add PNG fade (independent of shared overlays)."""
        val = max(0.0, float(value))
        self.settings["add_png_fade_seconds"] = val
        self.settings["transform_fade_seconds"] = val  # keep legacy key in sync
        self._save_settings()
        eff = self._get_add_png_effect()
        if eff is not None and hasattr(eff, "fade_seconds"):
            eff.fade_seconds = val
        self._log(f"Add PNG fade seconds set to {val}")

    def _set_fade(self, val: float, source: str = "studio"):
        val = max(0.0, float(val))
        self.settings["fade_seconds"] = val
        self._save_settings()
        # Shared overlay fade only — Transform PNG has its own control now.
        for eff_name in ("face_overlay", "full_overlay"):
            eff = self.loader.instances.get(eff_name)
            if eff is not None and hasattr(eff, "fade_seconds"):
                eff.fade_seconds = val
        # keep both spins in sync without recursing
        other = self.fade_spin_settings if source == "studio" else getattr(self, "fade_spin", None)
        if other is not None and abs(other.value() - val) > 1e-9:
            other.blockSignals(True)
            other.setValue(val)
            other.blockSignals(False)
        self._log(f"Fade seconds set to {val}")
