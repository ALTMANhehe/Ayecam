"""Platform layer for Ayecam.

Every OS-specific decision lives here so the rest of the app stays
platform-neutral:

* which OpenCV capture backend to use (V4L2 on Linux, DirectShow on
  Windows, anything on macOS);
* how to enumerate input cameras and the virtual-camera device;
* how to play sound files (external players on Linux, ``winsound`` on
  Windows).

Linux behaviour matches the historical implementation exactly: the same
``/dev/video*`` scanning, ``VIDIOC_QUERYCAP`` probing, and player-command
fallback order.  Windows gets an index-probing enumerator, the
``CAP_DSHOW`` backend, and ``OBS Virtual Camera`` as the default output
device (the worker already falls back to preview-only if the virtual
camera cannot be opened, so Windows runs without OBS too).

This module is deliberately import-safe on every platform: ``cv2`` and
``winsound`` are imported lazily, and the Linux-only ``fcntl`` ioctl is
guarded, so importing it on Windows (or in tests without OpenCV) never
fails.

Mobile (Android/iOS) is intentionally out of scope for now: PyQt6 and
``pyvirtualcam`` do not run there, so a mobile build would need a new UI
shell around the same platform abstraction.
"""

import os
import shutil
import subprocess
import sys
from pathlib import Path

IS_WINDOWS = sys.platform == "win32"
IS_LINUX = sys.platform.startswith("linux")
IS_MACOS = sys.platform == "darwin"

DEFAULT_VCAM_DEVICE_LINUX = "/dev/video10"
DEFAULT_VCAM_DEVICE_WINDOWS = "OBS Virtual Camera"
DEFAULT_VCAM_DEVICE_MACOS = "Ayecam"

# External sound players, in fallback order (Linux/macOS). ``paplay`` is
# WAV-only and filtered at call time.
_PLAYER_COMMANDS = [
    ["ffplay", "-nodisp", "-autoexit", "-loglevel", "quiet"],
    ["pw-play"],
    ["play"],
    ["paplay"],
]


def capture_backend():
    """OpenCV backend constant for opening the input webcam."""
    import cv2

    if IS_WINDOWS:
        # DirectShow opens far more reliably and with lower latency than
        # the default Media Foundation backend on Windows.
        return cv2.CAP_DSHOW
    if IS_LINUX:
        return cv2.CAP_V4L2
    return cv2.CAP_ANY


def open_camera(index):
    """Open input camera *index* with the platform backend.

    *index* may be an int (preferred everywhere) or a legacy
    ``/dev/videoN`` path string, which is parsed back to its number.
    """
    import cv2

    if isinstance(index, str) and index.startswith("/dev/video"):
        try:
            index = int(index[len("/dev/video"):])
        except ValueError:
            pass
    return cv2.VideoCapture(index, capture_backend())


def camera_label(index) -> str:
    """Human-readable label for a camera index, per platform."""
    if IS_LINUX and isinstance(index, int):
        return f"/dev/video{index}"
    return f"Camera {index}"


def default_vcam_device() -> str:
    """Default virtual-camera device string when none is configured."""
    if IS_WINDOWS:
        return DEFAULT_VCAM_DEVICE_WINDOWS
    if IS_MACOS:
        return DEFAULT_VCAM_DEVICE_MACOS
    return DEFAULT_VCAM_DEVICE_LINUX


def _v4l2_info(path: str):
    """Return ``(driver_name, is_video_capture)`` via ``VIDIOC_QUERYCAP``.

    ``is_video_capture`` is ``None`` when the ioctl is unavailable.  This
    is what keeps us from opening metadata-only nodes such as
    ``/dev/video1`` (the second node of a UVC webcam), which otherwise
    spew OpenCV/ffmpeg "Not a video capture device" spam and
    false-positive as cameras.  Linux only; returns ``(None, None)``
    everywhere else.
    """
    if not IS_LINUX:
        return None, None
    try:
        import ctypes
        import fcntl
        import struct

        fd = os.open(path, os.O_RDWR | os.O_NONBLOCK)
        try:
            buf = ctypes.create_string_buffer(104)
            fcntl.ioctl(fd, 0x80685600, buf, True)  # VIDIOC_QUERYCAP
            driver = buf.raw[0:16].split(b"\0")[0].decode(errors="ignore")
            _version, capabilities, device_caps = struct.unpack_from(
                "<III", buf.raw, 80
            )
            effective = device_caps if capabilities & 0x80000000 else capabilities
            return driver, bool(effective & 0x00000001)  # V4L2_CAP_VIDEO_CAPTURE
        finally:
            os.close(fd)
    except Exception:
        return None, None


def find_vcam_device() -> str:
    """First v4l2loopback node on Linux, else the platform default."""
    if IS_LINUX:
        for dev in sorted(Path("/dev").glob("video*")):
            driver, _is_cap = _v4l2_info(str(dev))
            if driver == "v4l2 loopback":
                return str(dev)
        return DEFAULT_VCAM_DEVICE_LINUX
    return default_vcam_device()


def find_cameras() -> list:
    """List input camera indexes available on this platform."""
    if IS_LINUX:
        return _find_cameras_linux()
    return _find_cameras_by_probe()


def _find_cameras_linux() -> list:
    import re

    cams = []
    for dev in sorted(Path("/dev").glob("video*")):
        m = re.match(r"video(\d+)$", dev.name)
        if not m:
            continue
        idx = int(m.group(1))
        driver, is_capture = _v4l2_info(str(dev))
        if driver == "v4l2 loopback":
            continue
        if is_capture is False:
            continue  # metadata-only node etc. — never probe it
        if is_capture is None:
            # ioctl unavailable: fall back to an explicit V4L2 probe
            cap = open_camera(idx)
            ok = cap.isOpened()
            cap.release()
            if not ok:
                continue
        cams.append(idx)
    return cams


def _find_cameras_by_probe(limit: int = 10) -> list:
    """Windows/macOS enumeration: probe indexes 0..limit-1."""
    cams = []
    for idx in range(limit):
        try:
            cap = open_camera(idx)
        except Exception:
            continue
        try:
            if cap.isOpened():
                # Touch one frame so phantom indexes that open but never
                # deliver frames are filtered out too.
                ok, _frame = cap.read()
                if ok:
                    cams.append(idx)
        except Exception:
            pass
        finally:
            cap.release()
    return cams


def play_sound_file(path: str, register_proc) -> bool:
    """Play *path* in a fresh player process; return True if started.

    Every call spawns a new process — deliberately no reuse/debounce —
    so rapid clicks on a soundboard button re-trigger playback
    immediately even while a previous instance is still playing.

    *register_proc* receives the ``subprocess.Popen`` handle (or is not
    called for the in-process Windows ``winsound`` path, which has
    nothing to register).
    """
    if not path or not os.path.exists(path):
        return False

    if IS_WINDOWS:
        return _play_sound_windows(path, register_proc)

    for prefix in _PLAYER_COMMANDS:
        exe = shutil.which(prefix[0])
        if exe is None:
            continue
        if prefix[0] == "paplay" and not str(path).lower().endswith(".wav"):
            continue  # paplay only handles WAV
        try:
            proc = subprocess.Popen(
                prefix + [path],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                stdin=subprocess.DEVNULL,
            )
        except Exception:
            continue
        register_proc(proc)
        return True
    return False


def _play_sound_windows(path: str, register_proc) -> bool:
    """Windows playback: external ``ffplay`` if present, else winsound."""
    exe = shutil.which("ffplay")
    if exe is not None:
        try:
            proc = subprocess.Popen(
                ["ffplay", "-nodisp", "-autoexit", "-loglevel", "quiet", path],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                stdin=subprocess.DEVNULL,
            )
        except Exception:
            proc = None
        if proc is not None:
            register_proc(proc)
            return True
    try:
        import winsound

        # Asynchronous so overlapping triggers don't block each other;
        # WAV only (winsound's limitation).
        winsound.PlaySound(path, winsound.SND_FILENAME | winsound.SND_ASYNC)
        return True
    except Exception:
        return False
