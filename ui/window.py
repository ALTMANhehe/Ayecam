"""Main window: layout, events and the preview refresh loop."""

import os
import sys
import time
import threading
import json
from pathlib import Path

from pipeline import platform as platform_layer
import cv2
from PyQt6.QtWidgets import (
    QApplication,
    QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QLabel,
    QPushButton, QTabWidget, QTableWidgetItem, QFrame, QGridLayout, QListWidgetItem,
    QScrollArea, QToolTip, QMessageBox, QSizePolicy, QSplitter,
)
from PyQt6.QtGui import (
    QIcon, QImage, QPixmap, QColor, QDesktopServices, QShortcut,
    QKeySequence,
)
from PyQt6.QtCore import Qt, QTimer, pyqtSignal, QThread, QEvent, QPoint, QUrl, QSize
from PyQt6 import sip

from app.config import (
    HERE, BUILT_IN_GESTURES, MODEL_HAND, MODEL_SEG,
    MODEL_FACE,
)
from engine.loader import EffectLoader
from engine.gestures import (
    load_bindings, _Gate,
)
from ui.themes import (
    MONOCHROME_QSS,
    _contrast_text,
)
from ui.settings_store import SETTINGS_FILE, _load_settings
from ui.sound_player import _prune_sound_procs, _stop_all_sounds
from ui.common import _widget_alive, _tint_pixmap
from ui.tabs.effects import EffectsTabMixin
from ui.tabs.gestures import GesturesTabMixin
from ui.tabs.overlays import OverlaysTabMixin
from ui.tabs.sounds import SoundsTabMixin
from ui.tabs.settings import SettingsTabMixin
from ui.tabs.debug import DebugTabMixin


class AyecamQt(EffectsTabMixin, GesturesTabMixin, OverlaysTabMixin, SoundsTabMixin, SettingsTabMixin, DebugTabMixin, QMainWindow):
    log_signal = pyqtSignal(str)
    api_signal = pyqtSignal(str)

    TOGGLE_LABELS = {
        "glitch": "Glitch",
        "goku_teleport": "Goku",
        "face_pixelate": "Face Pixelate",
        "face_overlay": "Face Overlay",
        "full_overlay": "Full Overlay",
        "transform_png": "Custom Overlay",
        "add_png": "Custom Overlay",
        "text_overlay": "Text Overlay",
        "disappear": "Disappear",
        "ascii": "ASCII",
    }


    BUTTON_ICONS = {
        "Start": "play", "Stop": "stop", "Screenshot": "screenshot",
        "Shots": "folder", "Flip: OFF": "flip", "Flip: ON": "flip",
        "Refresh": "refresh",
        "Add PNG": "add_image", "Add Image": "add_image", "Pick Overlay": "add_image",
        "Pick Overlay Image": "add_image", "Pick Image": "add_image",
        "Delete": "trash", "\U0001F5D1": "trash",
        "Reset": "reset", "Reset position": "reset",
        "Reset to Defaults": "reset", "Reset custom colors": "reset",
        "Draw": "pencil", "Erase": "eraser", "Auto": "auto",
        "Clear": "clear", "Clear Drawing": "clear", "Clear Log": "clear",
        "Save Preset": "save", "Save Bindings": "save",
        "Import": "import", "Import Script": "import",
        "Import Script (.py)": "import", "Export": "export",
        "Add Sound...": "add_sound", "Stop All Sounds": "mute",
        "Stop All Sounds (shhh)": "mute",
    }
    def __init__(self, worker_class=None):
        # app/main.py can hand in the camera worker; otherwise use the pipeline's
        if worker_class is None:
            from pipeline.worker import AyecamWorker as worker_class
        self._worker_class = worker_class
        super().__init__()
        self.setWindowTitle("Ayecam - Webcam Effects Studio (dont ask why its called ayecam)")
        self.resize(1280, 800)
        self.setMinimumSize(1100, 700)
        self.setAcceptDrops(True)

        self.settings = _load_settings()
        self.available_cameras = self._find_cameras()

        # --- gesture bindings (normalised; adds optional "sound" key) ---
        data = load_bindings()
        self.bindings_data = data
        self.bindings = data.get("bindings", {})
        self.gesture_list = list(data.get("gestures", BUILT_IN_GESTURES))
        for g in self.gesture_list:
            b = self.bindings.setdefault(g, {})
            b.setdefault("effect", "(None)")
            b.setdefault("mode", "hold")
            b.setdefault("sound", None)

        self.loader = EffectLoader()
        self.effect_names = self.loader.reload()

        # Apply saved Add PNG settings (multi-PNG).
        self.add_png_items = []  # list of dicts: {id,path}
        self._selected_add_png_id = None
        _tx_eff = self.loader.instances.get("add_png") or self.loader.instances.get("transform_png")
        if _tx_eff is not None:
            try:
                _tx_eff.fade_seconds = float(self.settings.get("add_png_fade_seconds",
                                                self.settings.get("transform_fade_seconds",
                                                self.settings.get("fade_seconds", 0.45))))
            except (TypeError, ValueError):
                pass
            saved_items = self.settings.get("add_pngs", [])
            if not isinstance(saved_items, list):
                saved_items = []
            # Migration from legacy single-PNG keys (no path was stored historically; nothing to recover)
            for it in saved_items:
                if not isinstance(it, dict):
                    continue
                path = it.get("path")
                if not path or not os.path.exists(path):
                    continue
                img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
                if img is None:
                    continue
                item_id = _tx_eff.add_png(path, img=img)
                if not item_id:
                    continue
                _tx_eff.set_size_scale(max(10, min(300, int(it.get("size_pct", 100)))) / 100.0, item_id=item_id)
                _tx_eff.set_anchor_mode(str(it.get("anchor_mode", "auto")), item_id=item_id)
                _tx_eff.set_manual_offset(int(it.get("offset_x", 0)), int(it.get("offset_y", 0)), item_id=item_id)
                self.add_png_items.append({"id": item_id, "path": path})
            if self.add_png_items:
                self._selected_add_png_id = self.add_png_items[-1]["id"]

        # Apply saved Text Overlay settings.
        self.text_overlay_color = (255, 255, 255)
        _txt_eff = self.loader.instances.get("text_overlay")
        if _txt_eff is not None:
            try:
                _txt_eff.set_text(str(self.settings.get("text_overlay_text", "")))
            except (TypeError, ValueError):
                pass
            try:
                _txt_eff.set_font_size(int(self.settings.get("text_overlay_size", 32)))
            except (TypeError, ValueError):
                pass
            try:
                _c = self.settings.get("text_overlay_color", [255, 255, 255])
                _txt_eff.set_color(int(_c[0]), int(_c[1]), int(_c[2]))
                self.text_overlay_color = (int(_c[0]), int(_c[1]), int(_c[2]))
            except (TypeError, ValueError, IndexError):
                self.text_overlay_color = (255, 255, 255)
            try:
                _txt_eff.set_font_family(str(self.settings.get("text_overlay_font", "")))
            except (TypeError, ValueError):
                pass
            try:
                _txt_eff.set_bold(bool(self.settings.get("text_overlay_bold", False)))
            except (TypeError, ValueError):
                pass
            try:
                _txt_eff.set_italic(bool(self.settings.get("text_overlay_italic", False)))
            except (TypeError, ValueError):
                pass
            try:
                _txt_eff.set_shadow(bool(self.settings.get("text_overlay_shadow", False)))
                _txt_eff.set_align(str(self.settings.get("text_overlay_align", "left")))
            except (TypeError, ValueError):
                pass
            try:
                _txt_eff.set_position(
                    int(self.settings.get("text_overlay_pos_x", 0)),
                    int(self.settings.get("text_overlay_pos_y", 0)))
            except (TypeError, ValueError):
                pass

        # --- sounds ---
        self.sounds = {}
        self.effect_sounds = {}
        self._load_sounds()

        # --- shared worker state (single dict referenced by the QThread) ---
        self.state = {
            "loader": self.loader,
            "bindings": self.bindings,
            "effect_sounds": self.effect_sounds,
            "gesture_list": self.gesture_list,
            "gesture_state": {
                g: {"pressed": False, "just_pressed": False,
                    "press_start": None, "release_start": None}
                for g in self.gesture_list
            },
            "gesture_gates": {g: _Gate() for g in ("two_hands_chest", "joined_palms", "fingers_forehead")},
            "effect_toggles": {g: False for g in self.gesture_list},
            "forced_effects": {},
            "background": None,
            "bg_state": "idle",
            "bg_phase_start": 0.0,
            "bg_frames": [],
            "bg_status": "Background: not captured",
            "gesture_status": "Hand: not detected",
            "transform_status": "",
            "last_detected_gesture": None,
            "last_detected_time": 0.0,
            "latest_preview": None,
            "latest_output": None,
            "trash_badges": [],
            "text_bbox": None,
            "text_handles": [],
            "png_handles": [],
            "selected_add_png_id": self._selected_add_png_id,
            "frame_counter": 0,
            "frame_lock": threading.Lock(),
            "models_ready": False,
            "stop_event": threading.Event(),
            "camera_index": self.available_cameras[0] if self.available_cameras else 0,
            "width": int(self.settings["width"]),
            "height": int(self.settings["height"]),
            "fps": int(self.settings["fps"]),
            "vcam_device": str(self.settings["vcam_device"]),
            "selector_mode": str(self.settings.get("selector_mode", "preview")),
            "chroma_similarity": float(self.settings.get("chroma_similarity", 0.35)),
            "gestures_enabled": bool(self.settings.get("gestures_enabled", True)),
            "air_draw_enabled": bool(self.settings.get("air_draw_enabled", False)),
            "air_draw_mode": str(self.settings.get("air_draw_mode", "draw")),
            "air_draw_color": tuple(self.settings.get("air_draw_color", (255, 255, 255))),
            "air_draw_thickness": int(self.settings.get("air_draw_thickness", 4)),
            "air_draw_strokes": [],  # [{color:(R,G,B), thickness:int, points:[(x,y),...]}]
            "air_draw_current": None, # same shape as a stroke, while pinching
            "air_draw_pinching": False,
            "air_draw_erasing": False,
            "air_draw_last": None,
            "air_draw_enabled": bool(self.settings.get("air_draw_enabled", False)),
            "air_draw_mode": str(self.settings.get("air_draw_mode", "draw")),
            "air_draw_color": tuple(self.settings.get("air_draw_color", (255, 255, 255))),
            "air_draw_thickness": int(self.settings.get("air_draw_thickness", 4)),
            "air_draw_strokes": [],  # [{color:(R,G,B), thickness:int, points:[(x,y),...]}]
            "air_draw_current": None, # same shape as a stroke, while pinching
            "air_draw_pinching": False,
            "air_draw_erasing": False,
            "air_draw_last": None,
            "chroma_key_rgb": tuple(self.settings.get("chroma_key_rgb", [0, 255, 0])),
        }
        self.forced_effects = self.state["forced_effects"]

        self.worker = None
        self.worker_thread = None
        self.http_server = None
        self._running = False
        self._last_shown_counter = -1
        self._toggle_buttons = {}
        self._gesture_status_items = {}
        self._sound_procs = []
        self.overlay_path = None
        self.transform_path = None  # legacy; no longer primary
        self.add_png_items = getattr(self, "add_png_items", [])
        self._selected_add_png_id = getattr(self, "_selected_add_png_id", None)
        self._preview_mirrored = bool(self.settings.get("preview_mirrored", False))
        self._last_status_msg = None
        # Drag-to-reposition state for an effect on the live preview.
        # Supports Add PNG (manual_offset) and Text Overlay (position).
        self._dragging_effect = None   # effect name being dragged, or None
        self._dragging_tx = False  # old name, kept so nothing yells
        self._drag_start_label_pos = None  # QPointF, where drag started (label coords)
        self._drag_offset_start = (0.0, 0.0)  # (x, y) offset at drag start
        self._drag_text_corner = None  # corner name when resizing text overlay
        self._drag_text_start_rect = None  # unclipped text rect at drag start
        self._drag_text_start_size = 32  # font size at drag start
        self._drag_png_start_placement = None  # (tx, ty, tw, th) at drag start
        self._drag_png_start_scale = 1.0
        self._drag_png_start_offset = (0.0, 0.0)
        self._drag_png_anchor_point = None
        self._last_frame_size = (0, 0)  # (w, h) of the frame last shown

        self._build_ui()
        self._restore_window_geometry()
        self._setup_shortcuts()
        self.log_signal.connect(self._append_log_ui)
        self.api_signal.connect(self._append_api_ui)

        self._poll_timer = QTimer(self)
        self._poll_timer.timeout.connect(self._poll_ui)
        self._poll_timer.start(33)

        self._apply_theme(str(self.settings.get("theme", "Monochrome")))
        self._refresh_image_previews()
        self._sync_add_png_controls_from_selection()
        self._log("Ready. Pick a camera and press Start.")
        self._log("Shortcuts: Ctrl+S screenshot, Ctrl+F flip preview, Ctrl+R refresh cameras, Esc stop.")
        self._log("Effects loaded: " + (", ".join(self.effect_names) if self.effect_names else "(none)"))
        # quick startup checks (simple stuff so it's easier to debug)
        missing_models = [m for m in (MODEL_HAND, MODEL_SEG, MODEL_FACE) if not os.path.exists(os.path.join(HERE, m))]
        if missing_models:
            self._log("Missing model files: " + ", ".join(missing_models))
        else:
            self._log("Model files found (hand/segment/face).")
        if self.available_cameras:
            self._log("Cameras found: " + ", ".join(platform_layer.camera_label(c) for c in self.available_cameras))
        else:
            self._log("No camera found right now. You can still open the app and press Refresh later.")
        try:
            if platform_layer.IS_WINDOWS:
                self._log("Windows/Discord: install OBS Studio and start OBS Virtual Camera, then select 'OBS Virtual Camera' in Discord.")
        except Exception:
            pass
        self.start_http_api()

    def _clear_stale_widget_refs(self):
        """Drop widget refs before deleting a rebuilt central widget."""
        for attr, value in list(vars(self).items()):
            if isinstance(value, (QWidget, QTableWidgetItem, QListWidgetItem)):
                setattr(self, attr, None)
        self._bg_preview_id = None
        self._last_shown_counter = -1

    def _find_cameras(self):
        cams = platform_layer.find_cameras()
        saved = self.settings.get("camera_index")
        try:
            saved = int(saved) if saved is not None else None
        except Exception:
            saved = None
        if saved is not None and saved in cams:
            cams = [saved] + [c for c in cams if c != saved]
        return cams

    def _update_status_bar(self):
        return  # bottom status line removed from the UI
        cam = getattr(self, "cam_combo", None)
        cam_text = cam.currentText() if _widget_alive(cam) else "(no camera)"
        if self._running:
            w, h = self._last_frame_size
            if w <= 0 or h <= 0:
                w = int(self.settings.get("width", 640))
                h = int(self.settings.get("height", 480))
        else:
            w = int(self.settings.get("width", 640))
            h = int(self.settings.get("height", 480))
        fps = self.settings.get("fps", 30)
        mirror = " | mirrored" if self._preview_mirrored else ""
        msg = (f"{'LIVE' if self._running else 'IDLE'} | {cam_text} | "
               f"{w}x{h} @ {fps} fps{mirror} | "
               "Ctrl+S shot · Ctrl+F flip · Esc stop")
        if msg != self._last_status_msg:
            self.statusBar().showMessage(msg)
            self._last_status_msg = msg

    def _save_settings(self):
        try:
            with open(SETTINGS_FILE, "w", encoding="utf-8") as f:
                json.dump(self.settings, f, indent=2)
        except Exception:
            pass

    def _save_window_geometry(self):
        try:
            self.settings["window_geometry"] = bytes(self.saveGeometry()).hex()
        except Exception:
            self.settings["window_geometry"] = None
        self._save_settings()

    def _setup_shortcuts(self):
        shortcuts = (
            ("Ctrl+S", self._save_screenshot),
            ("Ctrl+F", self._toggle_preview_flip_shortcut),
            ("Ctrl+R", self._refresh_cameras),
            ("Esc", self._panic_stop),
        )
        for key, slot in shortcuts:
            sc = QShortcut(QKeySequence(key), self)
            sc.activated.connect(slot)

    def _button_icon_colors(self):
        """(normal, checked) icon colors for the active theme."""
        name = str(self.settings.get("theme", "Graphite"))
        if name == "Custom":
            c = self._custom_theme_colors()
            return c["text"], _contrast_text(c["accent"])
        return {
            "Graphite": ("#D6D5D6", "#0A090A"),
            "Noctalia": ("#c9d1d9", "#ffffff"),
            "Christmas Dark": ("#f2e9e4", "#f7fff9"),
            "Blue": ("#e6f0ff", "#07111f"),
        }.get(name, ("#e0e0e0", "#111114"))

    def _set_button_icon(self, btn, icon_name=None):
        if icon_name is None:
            icon_name = btn.property("icon_name") or self.BUTTON_ICONS.get(btn.text())
        if btn is getattr(self, "chroma_color_btn", None):
            icon_name = "palette"
        if not icon_name:
            return
        raw = QPixmap(str(Path(HERE) / "icons" / "phosphor" / f"{icon_name}.png"))
        if raw.isNull():
            return  # no file: keep the text-only button
        normal, checked = self._button_icon_colors()
        if btn is getattr(self, "chroma_color_btn", None):
            normal = checked = "#000000"  # sits on the key color
        icon = QIcon()
        for color, mode, state in (
            (normal, QIcon.Mode.Normal, QIcon.State.Off),
            (checked, QIcon.Mode.Normal, QIcon.State.On),
            ("#838283", QIcon.Mode.Disabled, QIcon.State.Off),
            (checked, QIcon.Mode.Disabled, QIcon.State.On),
        ):
            icon.addPixmap(_tint_pixmap(raw, color, size=64), mode, state)
        btn.setProperty("icon_name", icon_name)
        btn.setIcon(icon)
        btn.setIconSize(QSize(16, 16))
        if btn is not getattr(self, "chroma_color_btn", None) and btn.text():
            label = btn.text().replace("\U0001F5D1", "").rstrip(".")
            if label and not btn.toolTip():
                btn.setToolTip(label)
            btn.setText("")
            btn.installEventFilter(self)

    def _apply_button_icons(self):
        for btn in self.findChildren(QPushButton):
            self._set_button_icon(btn)

    def _warn_popup(self, title, text):
        self._play_alert()
        QMessageBox.warning(self, title, text)

    def _info_popup(self, title, text):
        self._play_alert()
        QMessageBox.information(self, title, text)

    def _ask_popup(self, title, text):
        self._play_alert()
        answer = QMessageBox.question(
            self, title, text,
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No)
        return answer == QMessageBox.StandardButton.Yes

    def _on_tab_changed(self, idx):
        pass

    def _og_add_tab(self, widget, label, tabs=None):
        # Wrap each tab in a scroll area so its contents keep their natural
        # height and scroll vertically instead of being squeezed/pinched
        # into whatever height the window happens to have. widgetResizable
        # lets the content still stretch to fill a taller window.
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        widget.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        scroll.setWidget(widget)
        (self.tabs if tabs is None else tabs).addTab(scroll, label)

    def _og_build_ui(self):
        # The OG layout owns its own spacing/tab sizing. Clear the New-mode
        # layout handle so mode helpers don't keep poking it.
        self._main_layout = None
        central = QWidget()
        self.setCentralWidget(central)
        layout = QHBoxLayout(central)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(0)

        # Left 3/4: preview (2/3) over the fixed tool tabs (1/3). Right 1/4: the rest.
        free = QSizePolicy.Policy.Ignored
        left = QWidget()
        left.setSizePolicy(free, free)
        left.setMinimumWidth(640)
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(0, 0, 0, 0)
        self.preview_label = QLabel("Preview")
        self.preview_label.setMinimumSize(320, 220)
        self.preview_label.setSizePolicy(free, free)
        self.preview_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview_label.setStyleSheet(
            "background-color: #0A090A; color: #838283; "
            "border: 1px solid #302E31;"
        )
        self.preview_label.setScaledContents(False)
        self.preview_label.setMouseTracking(True)
        self.preview_label.installEventFilter(self)
        self.bottom_tabs = self._make_panel_tabs()
        self.bottom_tabs.setMinimumHeight(180)
        left_split = self._make_splitter(
            Qt.Orientation.Vertical, self.preview_label, self.bottom_tabs)
        left_layout.addWidget(left_split)

        self.tabs = self._make_panel_tabs()
        self.tabs.setMinimumWidth(320)
        self.tabs.setMaximumWidth(600)  # wider than this only stretches buttons
        self.tabs.currentChanged.connect(self._on_tab_changed)
        main_split = self._make_splitter(Qt.Orientation.Horizontal, left, self.tabs)
        layout.addWidget(main_split)
        self._splitters = {"main": main_split, "left": left_split}
        self._restore_splitters()

        effects = self._og_build_effects_tab()  # also creates the image boxes
        bottom = self.bottom_tabs
        self._og_add_tab(self._og_build_gestures_tab(), "Hand Gestures", bottom)
        self._og_add_tab(self._og_build_air_tab(), "Air Draw", bottom)
        self._og_add_tab(self._og_build_overlay_tab("face_overlay"), "Face Overlay", bottom)
        self._og_add_tab(self._og_build_overlay_tab("full_overlay"), "Full Overlay", bottom)
        self._og_add_tab(self._og_build_custom_tab(), "Custom Overlay", bottom)
        self._og_add_tab(self._og_build_text_tab(), "Text Overlay", bottom)
        self._og_add_tab(self._og_build_soundboard_tab(), "Sounds", bottom)
        self._og_add_tab(self._og_build_extensions_tab(), "Extensions", bottom)
        self._og_add_tab(effects, "Effects")
        self._og_add_tab(self._og_build_uploaded_tab(), "Uploaded")
        self._og_add_tab(self._og_build_sound_assign_tab(), "Assign")
        self._og_add_tab(self._build_presets_tab(), "Presets")
        self._og_add_tab(self._og_build_settings_tab(), "Settings")
        self._og_add_tab(self._og_build_api_tab(), "Debug")
        self._two_column_buttons(central)
        self._center_bottom_tabs()

    def _make_splitter(self, orientation, first, second):
        """Two panels with a handle between them that the user can drag."""
        split = QSplitter(orientation)
        split.setChildrenCollapsible(False)  # a panel can never vanish
        split.setHandleWidth(8)
        split.addWidget(first)
        split.addWidget(second)
        split.splitterMoved.connect(lambda *_: self._splitter_timer.start())
        return split

    def _restore_splitters(self):
        saved = self.settings.get("splitters") or {}
        defaults = {"main": [3000, 1000], "left": [2000, 1000]}
        for name, split in self._splitters.items():
            sizes = saved.get(name)
            if not (isinstance(sizes, list) and len(sizes) == 2
                    and all(isinstance(n, int) and n > 0 for n in sizes)):
                sizes = defaults[name]
            split.setStretchFactor(0, defaults[name][0] // 1000)
            split.setStretchFactor(1, 1)
            split.setSizes(sizes)
        # save shortly after dragging stops, not on every pixel
        self._splitter_timer = QTimer(self)
        self._splitter_timer.setSingleShot(True)
        self._splitter_timer.setInterval(400)
        self._splitter_timer.timeout.connect(self._save_splitters)

    def _save_splitters(self):
        self.settings["splitters"] = {n: s.sizes() for n, s in self._splitters.items()}
        self._save_settings()

    def _center_bottom_tabs(self):
        """Keep forms from stretching across a very wide bottom panel."""
        for i in range(1, self.bottom_tabs.count()):  # 0 = gestures, fills freely
            scroll = self.bottom_tabs.widget(i)
            scroll.widget().setMaximumWidth(980)
            scroll.setAlignment(Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop)

    def _make_panel_tabs(self):
        tabs = QTabWidget()
        tabs.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        tabs.setDocumentMode(True)
        bar = tabs.tabBar()
        bar.setObjectName("panelTabs")
        bar.setExpanding(False)
        bar.setDrawBase(False)
        return tabs

    @staticmethod
    def _two_column_buttons(root):
        """Turn every stack of full-width buttons into two columns."""
        for lay in root.findChildren(QVBoxLayout):
            i = 0
            while i < lay.count():
                run = []
                while i + len(run) < lay.count():
                    widget = lay.itemAt(i + len(run)).widget()
                    if not isinstance(widget, QPushButton):
                        break
                    run.append(widget)
                if len(run) > 1:
                    for _ in run:
                        lay.takeAt(i)
                    grid = QGridLayout()
                    grid.setSpacing(6)
                    for n, btn in enumerate(run):
                        grid.addWidget(btn, n // 2, n % 2)
                    lay.insertLayout(i, grid)
                i += 1

    def _build_ui(self):
        # Use the Classic (OG) UI only.
        self._og_build_ui()

    def _toggle_effect(self, effect_name: str):
        """Toggle an effect on/off (button text syncs via the poll timer)."""
        # Add PNG uses canonical name add_png in code but UI key is transform_png historically.
        canonical = effect_name
        if effect_name == "transform_png" and "add_png" in self.loader.instances:
            canonical = "add_png"
        if canonical not in self.loader.instances and effect_name not in self.loader.instances:
            self._log(f"Effect '{effect_name}' not found")
            return
        key = "transform_png" if effect_name in ("transform_png", "add_png") else effect_name
        new_state = not self.forced_effects.get(key, False)
        self.forced_effects[key] = new_state
        if key == "transform_png":
            self.forced_effects["add_png"] = new_state
        self._log(f"{self.TOGGLE_LABELS.get(key, key)}: {'ON' if new_state else 'OFF'}")
        if key == "disappear" and new_state and self.state.get("background") is None:
            self._log("Disappear needs a captured background — click Recapture Background.")

    def _release_all_effects(self):
        for effect_name in list(self.forced_effects.keys()):
            self.forced_effects[effect_name] = False
        for g in self.gesture_list:
            s = self.state["gesture_state"][g]
            s["pressed"] = False
            s["press_start"] = None
            s["release_start"] = time.monotonic()
            s["just_pressed"] = False
            self.state["effect_toggles"][g] = False
        self._log("Released all forced effects.")

    def eventFilter(self, obj, event):
        """Drag/resize Add PNG items or move/resize Text Overlay on the preview.

        - Trash badges on PNGs always win (remove just that PNG).
        - The selected PNG's 4 corner handles resize that PNG (10%–300%).
        - When text overlay is active, its 4 corner handles resize the text and
          clicking inside the text box moves it.
        - Otherwise the topmost Add PNG under the cursor is dragged (even while
          the text overlay is active, as long as the click is outside its box).
        - Dragging a PNG also selects it in the Add PNG panel.
        """
        if event.type() == QEvent.Type.ToolTip and isinstance(obj, QPushButton):
            QToolTip.showText(obj.mapToGlobal(QPoint(0, obj.height())), obj.toolTip(), obj)
            return True
        preview = getattr(self, "preview_label", None)
        if _widget_alive(preview) and obj is preview:
            et = event.type()
            if et == QEvent.Type.MouseButtonPress and event.button() == Qt.MouseButton.LeftButton:
                self._dragging_effect = None
                self._drag_add_png_id = None
                self._drag_text_corner = None

                frame_pt = self._preview_pos_to_frame_xy(event.position())
                if frame_pt is not None:
                    fx, fy = frame_pt

                    # Trash badge on top-left of a PNG removes just that PNG.
                    for bx0, by0, bx1, by1, item_id in reversed(
                            self.state.get("trash_badges", [])):
                        if bx0 <= fx <= bx1 and by0 <= fy <= by1 and item_id:
                            self._remove_add_png(item_id)
                            event.accept()
                            return True

                    # Selected PNG corner handle -> resize that PNG.
                    for hx0, hy0, hx1, hy1, corner, pid in self.state.get("png_handles", []):
                        if hx0 <= fx <= hx1 and hy0 <= fy <= hy1 and pid:
                            add_eff = self._get_add_png_effect()
                            item = (add_eff.get_png(pid) if add_eff is not None
                                    and hasattr(add_eff, "get_png") else None)
                            if item is not None and item.get("placement"):
                                p = item["placement"]
                                self._dragging_effect = "add_png_resize"
                                self._drag_add_png_id = pid
                                self._drag_text_corner = corner
                                self._drag_start_label_pos = event.position()
                                self._drag_png_start_placement = (
                                    float(p[0]), float(p[1]), float(p[2]), float(p[3]))
                                self._drag_png_start_scale = float(item.get("size_scale", 1.0))
                                off = item.get("manual_offset", (0.0, 0.0))
                                self._drag_png_start_offset = (float(off[0]), float(off[1]))
                                self._drag_png_anchor_point = item.get("_anchor_point")
                                self._select_add_png(pid)
                                self.preview_label.setCursor(
                                    Qt.CursorShape.SizeFDiagCursor
                                    if corner in ("tl", "br")
                                    else Qt.CursorShape.SizeBDiagCursor)
                                event.accept()
                                return True

                    # Text overlay corner handle -> resize text.
                    if bool(self.forced_effects.get("text_overlay", False)):
                        eff = self.loader.instances.get("text_overlay")
                        if eff is not None:
                            for hx0, hy0, hx1, hy1, corner in self.state.get("text_handles", []):
                                if hx0 <= fx <= hx1 and hy0 <= fy <= hy1:
                                    self._dragging_effect = "text_overlay_resize"
                                    self._drag_text_corner = corner
                                    self._drag_text_start_rect = (
                                        getattr(eff, "text_rect", None)
                                        or self.state.get("text_bbox"))
                                    self._drag_text_start_size = int(getattr(eff, "font_size", 32))
                                    self._drag_offset_start = (
                                        float(getattr(eff, "pos_x", 0.0)),
                                        float(getattr(eff, "pos_y", 0.0)))
                                    self.preview_label.setCursor(
                                        Qt.CursorShape.SizeFDiagCursor
                                        if corner in ("tl", "br")
                                        else Qt.CursorShape.SizeBDiagCursor)
                                    event.accept()
                                    return True

                            # Inside the text box -> move text overlay.
                            tb = self.state.get("text_bbox")
                            if tb and tb[0] <= fx <= tb[2] and tb[1] <= fy <= tb[3]:
                                self._dragging_effect = "text_overlay"
                                self._drag_start_label_pos = event.position()
                                self._drag_offset_start = (
                                    float(getattr(eff, "pos_x", 0.0)),
                                    float(getattr(eff, "pos_y", 0.0)))
                                self.preview_label.setCursor(Qt.CursorShape.SizeAllCursor)
                                event.accept()
                                return True

                # Add PNG drag (specific PNG by hit test)
                if bool(self.forced_effects.get("transform_png", False)) or bool(self.forced_effects.get("add_png", False)):
                    eff = self._get_add_png_effect()
                    if eff is not None and frame_pt is not None and hasattr(eff, "hit_test"):
                        item_id = eff.hit_test(frame_pt[0], frame_pt[1])
                        item = eff.get_png(item_id) if item_id and hasattr(eff, "get_png") else None
                        if item is not None and item_id is not None:
                            self._dragging_effect = "add_png"
                            self._drag_add_png_id = item_id
                            self._select_add_png(item_id)
                            ox, oy = item.get("manual_offset", (0.0, 0.0))
                            self._drag_start_label_pos = event.position()
                            self._drag_offset_start = (float(ox), float(oy))
                            p = item.get("placement")
                            self._drag_png_start_placement = (
                                (float(p[0]), float(p[1]), float(p[2]), float(p[3])) if p and len(p) == 4 else None
                            )
                            self.preview_label.setCursor(Qt.CursorShape.SizeAllCursor)
                            event.accept()
                            return True
                return super().eventFilter(obj, event)

            elif et == QEvent.Type.MouseMove:
                cur = event.position()
                label_size = self.preview_label.size()
                fw, fh = getattr(self, "_last_frame_size", (0, 0))
                scale = 0.0
                if fw > 0 and fh > 0 and label_size.width() > 0 and label_size.height() > 0:
                    scale = min(label_size.width() / fw, label_size.height() / fh)

                if self._dragging_effect is None:
                    # Cursor feedback over PNG/text handles and text box.
                    if scale > 0:
                        frame_pt = self._preview_pos_to_frame_xy(cur)
                        if frame_pt is not None:
                            fx, fy = frame_pt
                            handle = next(
                                (c for x0, y0, x1, y1, c, *_ in self.state.get("png_handles", [])
                                 if x0 <= fx <= x1 and y0 <= fy <= y1), None)
                            if handle is None:
                                handle = next(
                                    (c for x0, y0, x1, y1, c in self.state.get("text_handles", [])
                                     if x0 <= fx <= x1 and y0 <= fy <= y1), None)
                            if handle:
                                self.preview_label.setCursor(
                                    Qt.CursorShape.SizeFDiagCursor
                                    if handle in ("tl", "br")
                                    else Qt.CursorShape.SizeBDiagCursor)
                            else:
                                tb = self.state.get("text_bbox")
                                if (self.forced_effects.get("text_overlay", False)
                                        and tb and tb[0] <= fx <= tb[2] and tb[1] <= fy <= tb[3]):
                                    self.preview_label.setCursor(Qt.CursorShape.SizeAllCursor)
                                else:
                                    self.preview_label.setCursor(Qt.CursorShape.ArrowCursor)
                    return super().eventFilter(obj, event)

                start = self._drag_start_label_pos
                dx_label = cur.x() - start.x()
                dy_label = cur.y() - start.y()
                dx_frame = dx_label / scale if scale > 0 else 0.0
                dy_frame = dy_label / scale if scale > 0 else 0.0
                # Preview display may be horizontally mirrored; invert X delta so
                # dragging follows the cursor in frame coordinates.
                if getattr(self, "_preview_mirrored", False):
                    dx_frame = -dx_frame

                if self._dragging_effect == "add_png_resize":
                    p0 = self._drag_png_start_placement
                    corner = self._drag_text_corner
                    item_id = getattr(self, "_drag_add_png_id", None)
                    add_eff = self._get_add_png_effect()
                    start_scale = float(self._drag_png_start_scale)
                    if p0 and corner and item_id and add_eff is not None:
                        tx0, ty0, tw0, th0 = p0
                        start_w, start_h = max(1, tw0), max(1, th0)
                        ax, ay = {"tl": (tx0 + tw0, ty0 + th0),
                                  "tr": (tx0, ty0 + th0),
                                  "bl": (tx0 + tw0, ty0),
                                  "br": (tx0, ty0)}[corner]
                        frame_pt = self._preview_pos_to_frame_xy(cur)
                        if frame_pt is not None:
                            s_w = abs(frame_pt[0] - ax) / start_w
                            s_h = abs(frame_pt[1] - ay) / start_h
                            raw_ratio = max(0.05, min(20.0, max(s_w, s_h)))
                        else:
                            raw_ratio = max(0.05, min(20.0, 1.0 + (dx_frame + dy_frame) /
                                                      (start_w + start_h)))
                        new_scale = max(0.10, min(3.0, start_scale * raw_ratio))
                        ratio = new_scale / start_scale
                        new_w, new_h = start_w * ratio, start_h * ratio
                        if corner == "tl":
                            ntx, nty = ax - new_w, ay - new_h
                        elif corner == "tr":
                            ntx, nty = ax, ay - new_h
                        elif corner == "bl":
                            ntx, nty = ax - new_w, ay
                        else:
                            ntx, nty = ax, ay
                        # Auto placement scales around the item's anchor point;
                        # compensate manual_offset so the opposite corner stays put.
                        ap = self._drag_png_anchor_point or (tx0 + tw0 / 2.0, ty0 + th0 / 2.0)
                        sox, soy = self._drag_png_start_offset
                        auto_x = ap[0] + ((tx0 - sox) - ap[0]) * ratio
                        auto_y = ap[1] + ((ty0 - soy) - ap[1]) * ratio
                        new_ox, new_oy = ntx - auto_x, nty - auto_y
                        new_placement = (ntx, nty, new_w, new_h)
                        if hasattr(add_eff, "set_size_and_offset"):
                            try:
                                add_eff.set_size_and_offset(new_scale, new_ox, new_oy, item_id=item_id, placement=new_placement)
                            except TypeError:
                                add_eff.set_size_and_offset(new_scale, new_ox, new_oy, item_id=item_id)
                        else:
                            add_eff.set_size_scale(new_scale, item_id=item_id)
                            add_eff.set_manual_offset(new_ox, new_oy, item_id=item_id)
                        pct = max(10, min(300, int(round(new_scale * 100))))
                        for widget in (getattr(self, "transform_size_slider", None),
                                       getattr(self, "transform_size_spin", None)):
                            if widget is not None:
                                widget.blockSignals(True)
                                widget.setValue(pct)
                                widget.blockSignals(False)
                        for widget, val in ((getattr(self, "transform_offset_x_spin", None), new_ox),
                                            (getattr(self, "transform_offset_y_spin", None), new_oy)):
                            if widget is not None:
                                widget.blockSignals(True)
                                widget.setValue(int(round(val)))
                                widget.blockSignals(False)
                        self._sync_add_png_settings(persist=False)
                    event.accept()
                    return True

                if self._dragging_effect == "text_overlay_resize":
                    start_rect = self._drag_text_start_rect
                    start_size = self._drag_text_start_size
                    corner = self._drag_text_corner
                    if start_rect and corner:
                        rx0, ry0, rx1, ry1 = start_rect
                        start_w, start_h = max(1, rx1 - rx0), max(1, ry1 - ry0)
                        ax, ay = {"tl": (rx1, ry1), "tr": (rx0, ry1),
                                  "bl": (rx1, ry0), "br": (rx0, ry0)}[corner]
                        frame_pt = self._preview_pos_to_frame_xy(cur)
                        if frame_pt is not None:
                            s_w = abs(frame_pt[0] - ax) / start_w
                            s_h = abs(frame_pt[1] - ay) / start_h
                            ratio = max(0.05, min(20.0, max(s_w, s_h)))
                        else:
                            ratio = max(0.05, min(20.0, 1.0 + (dx_frame + dy_frame) /
                                                  (start_w + start_h)))
                        new_size = max(4, min(512, int(round(start_size * ratio))))
                        actual_ratio = new_size / float(start_size)
                        new_w, new_h = start_w * actual_ratio, start_h * actual_ratio
                        if corner == "tl":
                            nx, ny = ax - new_w, ay - new_h
                        elif corner == "tr":
                            nx, ny = ax, ay - new_h
                        elif corner == "bl":
                            nx, ny = ax - new_w, ay
                        else:
                            nx, ny = ax, ay
                        self._apply_text_overlay_geometry(nx, ny, size=new_size)
                    event.accept()
                    return True

                new_x = self._drag_offset_start[0] + dx_frame
                new_y = self._drag_offset_start[1] + dy_frame

                if self._dragging_effect == "text_overlay":
                    self._apply_text_overlay_geometry(new_x, new_y)
                elif self._dragging_effect == "add_png":
                    eff = self._get_add_png_effect()
                    item_id = getattr(self, "_drag_add_png_id", None)
                    if eff is not None and item_id and hasattr(eff, "set_manual_offset"):
                        item = eff.get_png(item_id) if hasattr(eff, "get_png") else None
                        base_p = getattr(self, "_drag_png_start_placement", None)
                        if (item is not None and base_p and len(base_p) == 4
                                and hasattr(eff, "set_size_and_offset")):
                            new_placement = (float(base_p[0]) + dx_frame, float(base_p[1]) + dy_frame,
                                             float(base_p[2]), float(base_p[3]))
                            try:
                                eff.set_size_and_offset(item.get("size_scale", 1.0), new_x, new_y,
                                                        item_id=item_id, placement=new_placement)
                            except TypeError:
                                eff.set_manual_offset(new_x, new_y, item_id=item_id)
                        else:
                            eff.set_manual_offset(new_x, new_y, item_id=item_id)
                        # sync controls if dragging selected
                        if item_id == getattr(self, "_selected_add_png_id", None):
                            self.transform_offset_x_spin.blockSignals(True)
                            self.transform_offset_y_spin.blockSignals(True)
                            self.transform_offset_x_spin.setValue(int(new_x))
                            self.transform_offset_y_spin.setValue(int(new_y))
                            self.transform_offset_x_spin.blockSignals(False)
                            self.transform_offset_y_spin.blockSignals(False)
                        self._sync_add_png_settings(persist=False)
                event.accept()
                return True

            elif et == QEvent.Type.MouseButtonRelease and event.button() == Qt.MouseButton.LeftButton:
                if self._dragging_effect is not None:
                    was_png_drag = self._dragging_effect in ("add_png", "add_png_resize")
                    self._dragging_effect = None
                    self._drag_add_png_id = None
                    self._drag_text_corner = None
                    self._drag_png_start_placement = None
                    self.preview_label.setCursor(Qt.CursorShape.ArrowCursor)
                    if was_png_drag:
                        self._sync_add_png_settings(persist=True)
                    event.accept()
                    return True
        return super().eventFilter(obj, event)

    def _on_camera_changed(self, _index):
        data = self.cam_combo.currentData()
        try:
            cam_idx = int(data)
        except Exception:
            return
        if cam_idx < 0:
            return
        self.settings["camera_index"] = cam_idx
        self.state["camera_index"] = cam_idx
        self._save_settings()

    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
        else:
            event.ignore()

    def dropEvent(self, event):
        urls = event.mimeData().urls()
        if urls:
            path = urls[0].toLocalFile()
            if path:
                self._set_overlay_image(path, source=" (drag-drop)")
            event.acceptProposedAction()
        else:
            event.ignore()

    def _start(self):
        if self._running:
            return
        if not self.available_cameras:
            self._log("No camera found. Plug in a webcam and press Refresh Cameras.")
            return
        cam_idx = self.cam_combo.currentData()
        if cam_idx is None or int(cam_idx) < 0:
            self._log("No camera available to start.")
            return

        # snapshot settings for this run
        self.settings["camera_index"] = int(cam_idx)
        self.settings["width"] = int(self.settings["width"])
        self.settings["height"] = int(self.settings["height"])
        self.settings["fps"] = int(self.settings["fps"])
        self.settings["vcam_device"] = self.vcam_edit.text().strip() or platform_layer.default_vcam_device()
        self._save_settings()

        self.state["camera_index"] = int(cam_idx)
        self.state["width"] = int(self.settings["width"])
        self.state["height"] = int(self.settings["height"])
        self.state["fps"] = int(self.settings["fps"])
        self.state["vcam_device"] = str(self.settings["vcam_device"])
        self.state["stop_event"] = threading.Event()

        self.worker = self._worker_class(self.state)
        self.worker.log_signal.connect(self._append_log_ui)
        self.worker.effect_sound_triggered.connect(self._on_effect_sound)
        self.worker_thread = QThread(self)
        self.worker.moveToThread(self.worker_thread)
        self.worker_thread.started.connect(self.worker.run)
        self.worker.finished_signal.connect(self._on_worker_finished)
        self.worker_thread.start()
        self._running = True
        self.start_btn.setEnabled(False)
        self.stop_btn.setEnabled(True)
        self.cam_combo.setEnabled(False)
        if hasattr(self, 'refresh_cam_btn'):
            self.refresh_cam_btn.setEnabled(False)
        self._sync_run_switch()
        self._log(f"Started camera {platform_layer.camera_label(int(cam_idx))}.")

    def _toggle_preview_flip(self, checked):
        self._preview_mirrored = bool(checked)
        self.settings["preview_mirrored"] = self._preview_mirrored
        self._save_settings()
        if hasattr(self, "flip_preview_btn"):
            self.flip_preview_btn.setText(f"Flip: {'ON' if checked else 'OFF'}")
        self._log(f"Preview mirror: {'ON' if checked else 'OFF'}")

    def _toggle_preview_flip_shortcut(self):
        if hasattr(self, "flip_preview_btn"):
            self.flip_preview_btn.setChecked(not self.flip_preview_btn.isChecked())
        else:
            self._toggle_preview_flip(not self._preview_mirrored)

    def _open_screenshots_folder(self):
        shots_dir = os.path.join(HERE, "screenshots")
        os.makedirs(shots_dir, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(shots_dir))
        self._log(f"Opened screenshots folder: {shots_dir}")

    def _panic_stop(self):
        _stop_all_sounds()
        if self._running:
            self._log("Panic stop: stopping camera and sounds.")
            self._stop()
        else:
            self._log("Stopped all sounds.")

    def _save_screenshot(self):
        st = self.state
        with st["frame_lock"]:
            frame = st.get("latest_preview")
            frame_copy = None if frame is None else frame.copy()
        if frame_copy is None:
            self._log("No frame to screenshot yet. Press Start first.")
            return

        shots_dir = os.path.join(HERE, "screenshots")
        os.makedirs(shots_dir, exist_ok=True)
        name = time.strftime("ayecam_%Y-%m-%d_%H-%M-%S.png")
        out_path = os.path.join(shots_dir, name)

        ok = cv2.imwrite(out_path, frame_copy)
        if ok:
            self._log(f"Screenshot saved: {out_path}")
        else:
            self._log("Could not save screenshot (idk why).")

    def _stop(self):
        self.state["stop_event"].set()

    def _refresh_cameras(self):
        if self._running:
            self._log("Stop the camera first, then refresh the camera list.")
            return
        current = self.cam_combo.currentData()
        try:
            current = int(current) if current is not None else None
        except Exception:
            current = None

        self.available_cameras = platform_layer.find_cameras()
        if current is not None and current in self.available_cameras:
            self.available_cameras = [current] + [c for c in self.available_cameras if c != current]

        self.cam_combo.blockSignals(True)
        self.cam_combo.clear()
        for c in self.available_cameras:
            self.cam_combo.addItem(platform_layer.camera_label(c), c)
        if not self.available_cameras:
            self.cam_combo.addItem("(no cameras found)", -1)

        idx = self.cam_combo.findData(current)
        if idx >= 0:
            self.cam_combo.setCurrentIndex(idx)
        elif self.cam_combo.count() > 0:
            self.cam_combo.setCurrentIndex(0)
        self.cam_combo.blockSignals(False)

        if self.available_cameras:
            names = ", ".join(platform_layer.camera_label(c) for c in self.available_cameras)
            self._log(f"Cameras found: {names}")
        else:
            self._log("No cameras found. Plug one in and try Refresh.")

    def _sync_run_switch(self, *_):
        for attr, on in (("start_btn", self._running), ("stop_btn", not self._running)):
            btn = getattr(self, attr, None)
            if _widget_alive(btn):
                btn.setChecked(on)

    def _on_worker_finished(self):
        if self.worker_thread is not None:
            self.worker_thread.quit()
            self.worker_thread.wait(3000)
            self.worker_thread = None
        self.worker = None
        self._running = False
        for attr, enabled in (("start_btn", True), ("stop_btn", False),
                              ("cam_combo", True), ("refresh_cam_btn", True)):
            widget = getattr(self, attr, None)
            if _widget_alive(widget):
                widget.setEnabled(enabled)
        self._sync_run_switch()

    def _poll_ui(self):
        _prune_sound_procs()
        st = self.state
        with st["frame_lock"]:
            frame = st["latest_preview"]
            counter = st["frame_counter"]
            frame_copy = None if frame is None else frame.copy()
        preview = getattr(self, "preview_label", None)
        if (frame_copy is not None and counter != self._last_shown_counter
                and _widget_alive(preview)):
            self._last_shown_counter = counter
            if getattr(self, "_preview_mirrored", False):
                frame_copy = cv2.flip(frame_copy, 1)
            rgb = cv2.cvtColor(frame_copy, cv2.COLOR_BGR2RGB)
            h, w = rgb.shape[:2]
            self._last_frame_size = (w, h)
            img = QImage(rgb.data, w, h, w * 3, QImage.Format.Format_RGB888).copy()
            pix = QPixmap.fromImage(img)
            label_size = preview.size()
            if label_size.width() > 0 and label_size.height() > 0:
                pix = pix.scaled(label_size, Qt.AspectRatioMode.KeepAspectRatio,
                                 Qt.TransformationMode.SmoothTransformation)
            preview.setPixmap(pix)

        bg_status = getattr(self, "bg_status_label", None)
        if _widget_alive(bg_status):
            text = st.get("bg_status", "Background: not captured")
            if bg_status.text() != text:
                bg_status.setText(text)

        # Background preview: repaint only when the captured snapshot changes.
        if _widget_alive(getattr(self, "background_preview_label", None)):
            bg_img = st.get("background")
            bg_id = id(bg_img) if bg_img is not None else None
            if bg_id != getattr(self, "_bg_preview_id", None):
                self._bg_preview_id = bg_id
                self._refresh_background_preview(bg_img)

        # Transform PNG anchor indicator. Auto: no frame-edge contact =
        # standing -> bottom; any contact = sitting -> middle. Manual
        # override wins. Prefer the worker-published status.
        anchor_label = getattr(self, "transform_anchor_label", None)
        if _widget_alive(anchor_label):
            text = st.get("transform_status") or ""
            if not text:
                try:
                    _tx = self._get_add_png_effect()
                    text = getattr(_tx, "anchor_status", None) if _tx is not None else None
                except Exception:
                    text = None
            if text and anchor_label.text() != text:
                anchor_label.setText(text)

        # sync toggle button labels with forced_effects (also covers API toggles)
        for name, btn in list(self._toggle_buttons.items()) + getattr(self, "_extra_toggles", []):
            if not _widget_alive(btn):
                continue
            on = bool(self.forced_effects.get(name, False))
            if name == "transform_png":
                on = on or bool(self.forced_effects.get("add_png", False))
            btn.setCheckable(True)
            btn.setChecked(on)
            text = f"{self.TOGGLE_LABELS[name]}: {'ON' if on else 'OFF'}"
            if btn.text() != text:
                btn.setText(text)

        # gesture tab indicators
        for g, item in list(self._gesture_status_items.items()):
            if item is None:
                continue
            try:
                if sip.isdeleted(item):
                    continue
            except Exception:
                pass
            binding = self.bindings.get(g, {})
            mode = binding.get("mode", "hold")
            if mode == "hold":
                active = bool(st["gesture_state"].get(g, {}).get("pressed", False))
            else:
                active = bool(st["effect_toggles"].get(g, False))
            new_text = "●" if active else "○"
            card = getattr(self, "_gesture_cards", {}).get(g)
            if _widget_alive(card):
                self._paint_gesture_card(card, active)
            if item.text() != new_text:
                item.setText(new_text)
                item.setForeground(QColor("#2ecc71" if active else "#999999"))

        self._update_status_bar()

    def start_http_api(self):
        from ui.api_server import start_http_api_server
        start_http_api_server(self)


def main():
    """Start the app (called by app/main.py)."""
    app = QApplication(sys.argv)
    app.setStyleSheet(MONOCHROME_QSS)
    win = AyecamQt()
    win.show()
    sys.exit(app.exec())
