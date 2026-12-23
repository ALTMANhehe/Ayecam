# Ayecam (Qt version)

Simple webcam-effects app. It reads your webcam, applies effects/gestures, and can send the result to a virtual camera.

> Use `app_qt.py` (this is the main version). `app.py` is old/legacy.

## What you need

- Python 3.10+ (works on Linux and Windows)
- A webcam
- Model files in this folder (already included in this repo):
  - `hand_landmarker.task`
  - `selfie_segmenter.tflite`
  - `face_detector.tflite`
- For virtual camera output (optional, but needed for Discord/Zoom camera output):
  - Linux: `v4l2loopback` kernel module
  - Windows: OBS Studio (provides OBS Virtual Camera)

## Quick install (Linux, recommended)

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

## Windows (from source)

```bat
windows_run_from_source.bat
```

Or build a portable EXE:

```bat
windows_build.bat
```

If virtual camera setup is missing, the app can still run in preview mode.

## Handy UI shortcuts

- `Ctrl+S` — save a screenshot of the current preview
- `Ctrl+F` — flip/mirror the preview
- `Ctrl+R` — rescan cameras (only while stopped)
- `Ctrl+M` — toggle New/Classic UI (handy for getting back from Classic)
- `Esc` — panic stop (stop camera + sounds)

The window size/position is remembered between runs, and screenshots are saved to `screenshots/`.

Popups (save failed, preset load blocked while the camera is running, and similar) play a short alert sound from `sounds/alert-6-by-vj.mp3`.

## Effects worth knowing about

- **Add PNG:** stack transparent PNGs on the preview, click a row to edit, drag on the preview to reposition or resize a corner.
- **Text Overlay:** topmost draggable text with font, color, bold/italic/shadow and alignment.
- **Disappear:** recapture the empty room first, then swap yourself out for the background on demand.

Both **New** and **Classic** UI modes expose these panels; Classic keeps the roomier OG layout.

## Themes and UI modes

Open **Settings** to change:

- **Theme:** Monochrome, Noctalia, Christmas Dark, Blue
- **UI mode:**
  - **New:** compact layout with short top tabs that fit without the left/right scroll arrows
  - **Classic:** a literal rebuild of the OG UI from the original `app_qt.py`, with scrollable tabs and big previews

Both choices are saved in `settings.json`. The bottom status bar also has a UI switch, so Classic is not a one-way trip.

Gesture names get their full column width and tooltips, so they do not turn into "..." in either mode. Presets can be imported from or exported to a JSON file with the buttons in the Presets tab. The New UI also has a Clear button beside the status log.

## Wizard idea (not built yet)

A short first-run wizard could walk through camera choice, Start, Discord/udev setup, and a first preset. It should reuse the current Qt frames/rows/QSS exactly, not introduce a new visual style.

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

Also try another camera in the **Input:** dropdown, then press **Refresh** if a
webcam was plugged in after the app opened.

## Using it in Discord

### Linux

First install the small udev rule once. Discord/Electron filters cameras by
the udev `ID_V4L_CAPABILITIES` tag, and `v4l2loopback` leaves this device
tagged as output-only, so Discord only shows your real webcam.

From this folder:

```bash
bash install/install-vcam-rule.sh
```

It will ask for your sudo password. It installs
`/etc/udev/rules.d/99-ayecam-vcam.rules`, which makes `/dev/video10` show up as
**Ayecam Virtual Camera**.

Then:

1. Start Ayecam and press **Start** in the app.
2. Open Discord and pick **Ayecam Virtual Camera**.
3. If Discord was already open, fully quit and reopen it.

### Windows

1. Install OBS Studio (for OBS Virtual Camera).
2. Start Ayecam and press **Start**.
3. In Discord, pick **OBS Virtual Camera**.

## Notes

- Your normal webcam is still used as input.
- Virtual camera is an output.
- The app picks a platform default virtual camera device, but you can change it in Settings.
- On Linux, this app can still run in preview mode if `v4l2loopback` is missing.
