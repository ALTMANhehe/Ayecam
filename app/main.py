#!/usr/bin/env python3
"""Ayecam entrypoint (composition root)."""

from __future__ import annotations

import os
import sys
from pathlib import Path

# Ensure project root is importable when run as `python app/main.py`.
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

# Silence OpenCV's chatty probe warnings before cv2 is imported anywhere.
os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")
os.environ.pop("QT_STYLE_OVERRIDE", None)
os.environ["CPUPROFILE_FREQUENCY"] = "0"

from pipeline import platform as platform_layer

if os.environ.get("WAYLAND_DISPLAY") and "QT_QPA_PLATFORM" not in os.environ:
    os.environ["QT_QPA_PLATFORM"] = "wayland"

from ui.window import main


if __name__ == "__main__":
    main()
