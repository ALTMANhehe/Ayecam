# CARP — Setup

Cross-platform webcam effects studio (PyQt6) for **Linux** and **Windows 11**.

- **Linux:** outputs to a v4l2loopback virtual camera.
- **Windows 11:** outputs to **OBS Virtual Camera** (via `pyvirtualcam`) so it works in Discord/Zoom/Teams.

For the full code layout, see [`../STRUCTURE.md`](../STRUCTURE.md).

## Project layout (current)

```text
CARP/
├── app/
│   ├── main.py                 # entrypoint / composition root
│   └── config.py               # paths and shared constants
├── pipeline/
│   ├── worker.py               # capture loop, MediaPipe, vcam, effect application
│   └── platform.py             # camera discovery / OS helpers
├── ui/
│   ├── window.py               # main window state/composition
│   ├── tabs.py                 # tab builders
│   ├── handlers.py             # UI actions
│   ├── themes.py               # themes / QSS
│   ├── settings_store.py       # settings load/save helpers
│   └── api_server.py           # local HTTP API / viewer
├── engine/
│   ├── air_draw.py             # air-draw logic
│   ├── gestures.py             # gesture detection/bindings helpers
│   ├── loader.py               # effect plugin loader
│   └── effects/                # drop-in effect plugins
│       ├── base.py             # Effect base class / shared mask helpers
│       ├── transform_png.py    # "Add PNG" effect (name: add_png)
│       ├── watchdog_ayelinn.py # watchdog-Ayelinn(WIP) vanish effect
│       └── ...
├── config/
│   ├── gestures.json           # default gesture bindings
│   └── sounds.json             # default sound mappings
├── packaging/
│   └── CARP.spec             # PyInstaller build spec
├── docs/
│   ├── SETUP.md
│   └── RELEASE.md
├── hand_landmarker.task        # MediaPipe hand model
├── selfie_segmenter.tflite     # MediaPipe segmentation model
├── face_detector.tflite        # MediaPipe face model
├── requirements.txt
└── README.md
```

## Plugin contract

Each effect module in `engine/effects/` may define one or more subclasses of
`Effect` (from `engine.effects.base`). The loader (`engine/loader.py`)
auto-discovers them.

```python
from engine.effects.base import Effect


class MyEffect(Effect):
    name = "my_effect"  # shown in gesture-binding / toggle lists

    def apply(self, frame, background, person_mask, active, dt, raw_frame=None):
        # frame:       current BGR camera frame (np.ndarray uint8, HxWx3)
        # background:  captured background frame, or None
        # person_mask: segmentation mask (uint8, 255 = person), or None
        # active:      whether the effect is currently triggered/toggled on
        # dt:          seconds since last frame
        # raw_frame:   clean camera frame before effect compositing (optional)
        # return:      BGR uint8 frame with the same (H, W, 3) shape
        return frame
```

Notes:
- Keep the return value BGR `uint8` and the same `(H, W, 3)` shape.
- Use `raw_frame` for detection/analysis when you need the uncomposited frame.
- `engine/effects/base.py` also provides helpers like `mask_alpha(...)` and `person_bounds(...)`.

## Linux setup (v4l2loopback)

### 1. Install and load the v4l2loopback kernel module

The virtual camera is **not** created by CARP itself — Linux needs the
`v4l2loopback` kernel module. Without it you get
`WARNING: virtual camera unavailable (Device /dev/video10 does not exist.)`
and preview-only mode.

**Fedora** (module is in RPM Fusion):

```bash
sudo dnf install https://download1.rpmfusion.org/free/fedora/rpmfusion-free-release-$(rpm -E %fedora).noarch.rpm
sudo dnf install akmod-v4l2loopback
sudo akmods --force          # builds the module for your kernel
sudo modprobe v4l2loopback video_nr=10 card_label="CARP" exclusive_caps=1
```

If `modprobe` fails with `Required key not available`, Secure Boot is blocking
the unsigned module — enroll the akmods MOK key or disable Secure Boot, then
reboot and retry `modprobe`.

**Ubuntu / Debian / Arch:**

```bash
sudo apt install v4l2loopback-dkms v4l2loopback-utils   # Ubuntu/Debian
# or: sudo pacman -S v4l2loopback-dkms                   # Arch
sudo modprobe v4l2loopback video_nr=10 card_label="CARP" exclusive_caps=1
```

This creates `/dev/video10` (or the device number you choose). Verify it:

```bash
ls -l /dev/video10
v4l2-ctl --list-devices   # or: v4l2-ctl -d /dev/video10 --info
```

To load it on boot with the same options:

```bash
echo 'options v4l2loopback video_nr=10 card_label="CARP" exclusive_caps=1' | sudo tee /etc/modprobe.d/v4l2loopback.conf
echo v4l2loopback | sudo tee /etc/modules-load.d/v4l2loopback.conf
```

If Discord/Vesktop still hides the camera, run `sudo bash install/install-vcam-rule.sh`
(sets the udev capture tag for `/dev/video10`), then restart Discord.

CARP also re-checks for the loopback device every couple of seconds, so you can
run `modprobe` while CARP is already running without restarting it.

### 2. Python environment

```bash
cd /path/to/CARP
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

`requirements.txt` includes OpenCV, NumPy, Pillow, PyQt6, MediaPipe, and pyvirtualcam.

### 3. Model files

Place these model files in the project root (they are included in this repo / packaged builds):

- `hand_landmarker.task`
- `selfie_segmenter.tflite`
- `face_detector.tflite`

Without these files, the app can still start, but hand/segmentation/face-dependent features are limited.

### 4. Run

```bash
source .venv/bin/activate
python3 app/main.py
```

1. Press **Start** to open the camera and begin streaming to the virtual camera device.
2. On first start, step out of frame during the background countdown so CARP can capture a clean background. Use **Recapture Background** anytime.
3. Bind gestures/effects in the Gestures tab, or use the Quick Toggles.
4. Add/import effect scripts in the Extensions tab and reload effects.

### 5. Select the virtual camera in Discord (Linux)

1. Start CARP and press **Start** so the virtual device is producing frames.
2. In Discord: **User Settings → Voice & Video → Camera**.
3. Select `CARP` / `/dev/video10`.

Wayland note: if Discord does not list the virtual camera, try running Discord under X11/XWayland or verify portal/device access.

## Windows setup

The easiest path is the portable release zip (see [`../README.md`](../README.md)).

From source:

```bat
windows_run_from_source.bat
```

Build a portable folder:

```bat
windows_build.bat
```

This uses `packaging/CARP.spec` and produces `dist\CARP\CARP.exe`.

## Local files

- `settings.json` — local UI/runtime settings (saved in writable/project dir)
- `presets.json` — local presets (saved in writable/project dir)
- `config/gestures.json` — default gesture bindings
- `config/sounds.json` — default sound mappings
