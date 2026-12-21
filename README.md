# Ayecam (Qt version)

Simple webcam-effects app. It reads your webcam, applies effects/gestures, and can send the result to a virtual camera.

> Use `app_qt.py` (this is the main version). `app.py` is old/legacy.

## What you need (Linux)

- Python 3.10+ (you have Python 3.14)
- A webcam
- Model files in this folder (already included in this repo):
  - `hand_landmarker.task`
  - `selfie_segmenter.tflite`
  - `face_detector.tflite`
- For virtual camera output (optional, but needed for Discord/Zoom camera output):
  - `v4l2loopback` kernel module

## Quick install (recommended)

From this folder:

```bash
python -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt
```

## Run

```bash
.venv/bin/python app_qt.py
```

If virtual camera setup is missing, the app can still run in preview mode.

## Handy UI shortcuts

- `Ctrl+S` — save a screenshot of the current preview
- `Ctrl+F` — flip/mirror the preview
- `Ctrl+R` — rescan cameras (only while stopped)
- `Esc` — panic stop (stop camera + sounds)

The window size/position is remembered between runs, and screenshots are saved to `screenshots/`.

## Scene Presets

The **Presets** tab saves a whole setup into `presets.json`:

- resolution, FPS, camera choice, theme, fade settings
- gesture bindings
- soundboard sounds and effect-sound assignments
- overlay/transform image paths

Use it like this:

1. Set up the app how you like it.
2. Go to **Presets**.
3. Type a name like `Stream Setup` and click **Save Preset**.
4. Later, stop the camera, select the preset, and click **Load**.
5. Double-click a preset in the list to load it too.

Loading replaces the current setup, so it asks for confirmation first.

## If the camera does not start

The app sets `CPUPROFILE_FREQUENCY=0` before importing MediaPipe. Some desktops
give apps `RLIMIT_RTTIME=0`, and MediaPipe 1.x can kill itself with `SIGKILL`
when you press Start. That env var disables the broken internal profiler.

If it still closes when you press Start, run it manually with the workaround:

```bash
cd "/home/neptune/Git Pulls/Ayecam"
CPUPROFILE_FREQUENCY=0 .venv/bin/python app_qt.py
```

Also try the other camera in the **Input:** dropdown (`/dev/video0` and
`/dev/video2` are both listed on this machine), then press **Refresh** if a
webcam was plugged in after the app opened.

## Linux virtual camera setup (for Discord etc.)

```bash
sudo modprobe v4l2loopback video_nr=10 card_label="Ayecam" exclusive_caps=1
```

Then start Ayecam and pick the virtual camera device (default is usually `/dev/video10`).

## Notes

- First run creates local config files like `settings.json`, `gestures.json`, `sounds.json` (these are ignored by git).
- If something fails, check the status/log panel in the app for missing models/camera/vcam errors.
