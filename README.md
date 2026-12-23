# Ayecam — Webcam Effects Studio

Cross-platform webcam effects app (PyQt6) for Linux and Windows.

- **Linux:** virtual camera via `v4l2loopback` (default `/dev/video10`).
- **Windows 11:** virtual camera via **OBS Virtual Camera** (install OBS Studio once). Ayecam sends the processed video to OBS Virtual Camera so you can pick it in Discord/Zoom/Teams.

## Windows (easiest, for Discord)

1. Download `Ayecam-Windows-Portable.zip` (from Releases/Actions), right-click → **Extract All…** (don’t run from inside the zip).
2. Open the extracted `Ayecam` folder and run `Ayecam.exe`. (If SmartScreen appears: **More info → Run anyway**.)
3. Install **OBS Studio** (free) once and click **Start Virtual Camera** in OBS.
4. Open Ayecam and press **Start**. You’ll see effects in the Ayecam preview.
5. In **Discord → Settings → Voice & Video → Camera**, choose **OBS Virtual Camera**.  
   Your effects will show up in Discord (the camera name appears as “OBS Virtual Camera”).

> Notes: Discord needs a camera device, so OBS Virtual Camera is required on Windows. If you see a `python312.dll` / `vcruntime140*.dll` error, install the **Microsoft Visual C++ Redistributable (x64)**: https://aka.ms/vs/17/release/vc_redist.x64.exe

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
