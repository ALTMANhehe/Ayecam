# Ayecam — Webcam Effects Studio

Modular Python desktop webcam-effects studio (PyQt6) for **Linux** and **Windows**.

- Linux: outputs to a v4l2loopback virtual camera.
- Windows 11: outputs to **OBS Virtual Camera** (via `pyvirtualcam`) so it works in **Discord/Zoom/Teams**.

## File tree

```
Ayecam/
├── app_qt.py                   # main application (Qt UI + capture worker)
├── app_config.py               # shared paths/constants
├── gestures.py                 # gesture detection/bindings helpers
├── effects_loader.py           # effect plugin loader
├── api_server.py               # local HTTP API / OBS viewer
├── ui_themes.py                # theme styles
├── gestures.json               # persisted gesture -> effect bindings
├── SETUP.md                    # this file
├── effects/
│   ├── __init__.py             # package marker + contract docstring
│   ├── effect_base.py          # shared Effect base class (plugin contract)
│   ├── crow_vanish.py          # built-in effect: crow vanish (flapping crows)
│   └── ember_sparks.py         # second sample effect: rising embers
```

## Plugin contract

Each effect module in `effects/` may define one or more subclasses of
`Effect` (from `effects.effect_base`). The host auto-discovers them:

```python
class Effect:
    name = "effect_name"          # shown in the gesture-binding dropdowns

    def apply(self, frame, background, person_mask, active, dt) -> np.ndarray:
        """
        frame      : np.ndarray  BGR uint8, (H, W, 3) current camera frame
        background : np.ndarray or None  BGR uint8 captured background
        person_mask: np.ndarray or None  uint8 (H, W); 255 = person, 0 = background
        active     : bool        bound gesture signal (debounced / toggled)
        dt         : float       seconds since previous frame
        returns    : np.ndarray  BGR uint8 composited frame, same shape as frame
        """
        return frame
```

## Linux / Wayland setup

### 1. Load the v4l2loopback kernel module

```bash
sudo modprobe v4l2loopback video_nr=10 card_label="Ayecam" exclusive_caps=1
```

This creates `/dev/video10`. Verify it:

```bash
v4l2-ctl --list-devices   # or: ls /dev/video*
```

To make the module load on boot, add a file in `/etc/modules-load.d/`, e.g.
`/etc/modules-load.d/v4l2loopback.conf`:

```
v4l2loopback
```

### 2. Python virtual environment (Python 3.14)

```bash
cd /home/ayelinn/Ayecam
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install opencv-python numpy Pillow pyvirtualcam mediapipe
```

> `mediapipe` provides the Tasks API (`mediapipe.tasks.python.vision`).
> Place the two model files in the project root:
> - `hand_landmarker.task`   (HandLandmarker bundle)
> - `selfie_segmenter.tflite` (ImageSegmenter)
>
> Without these files, the app still runs but gesture detection and
> segmentation are disabled.

### 3. Run

```bash
source .venv/bin/activate
python3 app_qt.py
```

1. Press **Start** — the app opens the webcam, loads models, and begins
   streaming to `/dev/video10` (or the device you typed in).
2. On first start, a countdown appears: step out of frame so a clean
   median background is captured. Press **Recapture Background** anytime.
3. In the **Gesture Bindings** panel choose a gesture, trigger mode
   (`hold` or `toggle`) and an effect from the dropdown. Bindings are
   saved to `gestures.json`.
4. Use **Import Script (.py)** to copy a new effect file into `effects/`
   and reload plugins without restarting the app.

### 4. Select the virtual camera in Discord

1. Start Ayecam and press **Start** so `/dev/video10` is producing frames.
2. Open Discord → **User Settings** (gear icon) → **Voice & Video**.
3. Under **Video Settings**, set **Camera** to `Ayecam` (or `/dev/video10`).
4. Your Discord video feed will now show the effect output.

> **Wayland note:** Some Electron apps (Discord) pick up v4l2 devices fine
> on Wayland via XWayland. If Discord does not list the virtual camera,
> launch Discord under X11, or install `xdg-desktop-portal-gtk` and ensure
> the portal picks up the v4l2loopback node.

## Controls reference

| Panel | What it does |
|-------|--------------|
| Virtual Camera | Device path (default `/dev/video10`), Start / Stop |
| Background | Recapture background with on-screen countdown |
| Gesture Bindings | Per-gesture effect + mode (`hold`/`toggle`), live active indicators |
| Plugins / Scripts | Import a `.py` effect script and reload plugins live |
| Status | Log of model loading, device start, effect errors |
