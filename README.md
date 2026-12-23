# Ayecam — Webcam Effects Studio

Cross-platform webcam effects app (PyQt6) for Linux and Windows.

- **Linux:** virtual camera via `v4l2loopback` (default `/dev/video10`).
- **Windows 11:** virtual camera via **OBS Virtual Camera** (install OBS Studio once). Ayecam sends the processed video to OBS Virtual Camera so you can pick it in Discord/Zoom/Teams.

## Windows (easiest, for Discord)

1. Download the Windows build (from Releases) and run `Ayecam.exe` (or run `windows_run_from_source.bat` if using source).
2. Install **OBS Studio** (free) once and make sure **OBS Virtual Camera** is available.
3. Open Ayecam and press **Start**. You’ll see effects in the Ayecam preview.
4. In **Discord → Settings → Voice & Video → Camera**, choose **OBS Virtual Camera**.  
   Your effects will show up in Discord (the camera name appears as “OBS Virtual Camera”).

> Note: Discord can only use a camera device, so the OBS Virtual Camera driver is required on Windows.

## Run from source (Windows)

```bat
windows_run_from_source.bat
```
(Needs Python 3.11/3.12 recommended.)

## Build a Windows `.exe` (on Windows)

```bat
windows_build.bat
```
Produces `dist\Ayecam\Ayecam.exe` (portable folder). Zip the `dist\Ayecam` folder to share.

## Linux (v4l2loopback)

```bash
sudo modprobe v4l2loopback video_nr=10 card_label="Ayecam" exclusive_caps=1
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python3 app_qt.py
```

See `SETUP.md` for details.
