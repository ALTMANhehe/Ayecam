# Ayecam — Webcam Effects Studio

Cross-platform webcam effects app (PyQt6) for **Linux** and **Windows 11**.

Ayecam applies real-time effects to your webcam and can output the result as a virtual camera so it works in **Discord, Zoom, and Teams**.

- **Linux:** virtual camera via `v4l2loopback` (default `/dev/video10`).
- **Windows 11:** virtual camera via **OBS Virtual Camera** (install OBS Studio once). Ayecam sends the processed video to OBS Virtual Camera so you can pick it in Discord/Zoom/Teams.

> Run the app with `python app/main.py` (from the project root).

## Features

- Real-time webcam preview with gesture-driven and manual effects.
- **Add PNG:** multiple PNGs, drag to move, corner-resize handles, per-PNG size/anchor/offset, optional anchor (auto/bottom/middle/off), and per-PNG fade.
- **Text Overlay:** draggable topmost text with font, size, color, bold/italic/shadow, and left/center/right alignment.
- **Disappear:** manual toggle that hides/shows you using a captured background (independent of PNGs).
- **ASCII:** silhouette-only ASCII effect (uses the person segmentation mask) with tight character spacing; available in Quick Toggles and bindable to gestures.
- Face pixelate, overlays, glitch, and other effects.
- Presets (save/load/import/export), themes (Monochrome/Noctalia/Christmas Dark/Blue), New/Classic UI modes, screenshots, camera refresh/flip/shortcuts.
- Gesture bindings + soundboard support.
- **Air draw / erase** (Gestures → **Hand controls**): draw in the air with your hand, with its own on/off switch separate from **Enable hand gesture effects** so the two don't conflict.

### Air draw / erase

In the **Gestures** tab under **Hand controls**:

- **Enable hand gesture effects** — master switch for gesture-triggered effects.
- **Enable air draw / erase** — master switch for air drawing/erasing (independent of gesture effects).
- **Draw / Erase / Auto** — mutually exclusive tool buttons; picking one also enables air draw.
  - **Draw:** pinch thumb + index to draw.
  - **Erase:** make a closed fist to erase.
  - **Auto:** pinch to draw and closed fist to erase without switching tools.
- **Stroke** — color picker (applies to new lines only) and shared **Thickness** (px) for new stroke width and eraser size.
- **Clear Drawing** — removes all strokes.

The cursor sits at the midpoint between thumb and index: a thin black ring when idle, green center while pinching, and a red circle while erasing.

## Windows (easiest, for Discord)

1. Download `Ayecam-Windows-Portable.zip` (from [Releases](../../releases/latest) or a **Build Windows** Actions run), right-click → **Extract All…** (don’t run from inside the zip).
2. Open the extracted `Ayecam` folder and run `Ayecam.exe`. (If SmartScreen appears: **More info → Run anyway**.)
3. Install **OBS Studio** (free) once: https://obsproject.com/download — open OBS and click **Start Virtual Camera** once.
4. Open Ayecam, pick your camera, and press **Start**. You’ll see effects in the Ayecam preview.
5. In **Discord → Settings → Voice & Video → Camera**, choose **OBS Virtual Camera**.  
   Your effects will show up in Discord (the camera name appears as “OBS Virtual Camera”, not “Ayecam”).

> **Notes**
> - Keep the `_internal` folder next to `Ayecam.exe` — it holds the normal runtime libraries, models, icons, and effects bundled with the app. Don't delete or move it.
> - Discord needs a camera device, so OBS Virtual Camera is required on Windows (OBS doesn't need to be used for recording/streaming).
> - If you see a `python312.dll` / `vcruntime140*.dll` / LoadLibrary error, install the **Microsoft Visual C++ Redistributable (x64)**: https://aka.ms/vs/17/release/vc_redist.x64.exe and run `Ayecam.exe` again.

## Run from source (Windows)

```bat
windows_run_from_source.bat
```

Needs Python 3.11/3.12 recommended. The script creates a venv, installs `requirements.txt`, and launches `app/main.py`.

## Build a Windows `.exe` (on Windows)

```bat
windows_build.bat
```

Produces `dist\Ayecam\Ayecam.exe` (portable folder). You can also use the **Build Windows** GitHub Actions workflow to produce `Ayecam-Windows-Portable.zip`.

## Linux (v4l2loopback)

```bash
sudo modprobe v4l2loopback video_nr=10 card_label="Ayecam" exclusive_caps=1
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python3 app/main.py
```

See [`docs/SETUP.md`](docs/SETUP.md) for setup details and [`STRUCTURE.md`](STRUCTURE.md) for the code layout/ownership map.

## Handy UI shortcuts

- `Ctrl+S` — save a screenshot of the current preview
- `Ctrl+F` — flip/mirror the preview
- `Ctrl+R` — rescan cameras (only while stopped)
- `Ctrl+M` — toggle New/Classic UI
- `Esc` — panic stop (stop camera + sounds)

Window size/position is remembered between runs. Screenshots are saved to `screenshots/`.

## Themes and UI modes

Open **Settings** to change:

- **Theme:** Monochrome, Noctalia, Christmas Dark, Blue
- **UI mode:** **New** (compact tabs) or **Classic** (OG layout). Both are saved in `settings.json`; the bottom status bar also has a UI switch.

## Notes

- MediaPipe model files (`hand_landmarker.task`, `selfie_segmenter.tflite`, `face_detector.tflite`) are bundled in the packaged build and included in this repo.
- Settings/bindings are saved locally (`settings.json`, `gestures.json`).
- If virtual camera setup is missing, the app can still run in preview mode.
