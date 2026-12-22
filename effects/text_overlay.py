"""Text Overlay effect for Ayecam.

Draws a line of text over the live camera preview, on top of all other
effects (highest application priority). Supports:

* arbitrary text content
* font size (px)
* text color (RGB)
* font family (TTF/OTF resolved via Pillow; falls back to PIL's default
  bitmap font when no matching font file is found)
* bold / italic (via font style name matching)
* drop shadow (simple offset black halo)
* position (X/Y offset in frame pixels, measured from the frame's top-left)

The text is rendered with Pillow and alpha-blended onto the BGR frame so it
appears over everything, including the Transform PNG and face overlays.

Plugin contract (see effects/__init__.py)::

    class TextOverlayEffect(Effect):
        name = "text_overlay"

        def apply(self, frame, background, person_mask, active, dt,
                  raw_frame=None) -> np.ndarray:
            ...
"""

import os

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from effect_base import Effect

HERE = os.path.dirname(os.path.abspath(__file__))

# System font directories searched when resolving a font family name to a
# TTF/OTF file. Ordered so user fonts take priority over system fonts.
FONT_DIRS = [
    os.path.expanduser("~/.fonts"),
    os.path.expanduser("~/.local/share/fonts"),
    "/usr/local/share/fonts",
    "/usr/share/fonts",
    "/System/Library/Fonts",          # macOS
    "/Library/Fonts",                  # macOS
    "C:\\Windows\\Fonts",              # Windows
]


def _find_font_file(family: str):
    """Return a path to a TTF/OTF file matching *family*, or None.

    The match is case-insensitive and ignores common style suffixes
    (``Bold``, ``Italic``, ...). Exact stem-prefix matches win over fuzzy
    substring matches.
    """
    if not family:
        return None
    key = family.strip().lower()
    for suffix in (" bold italic", " bolditalic", " bold-italic",
                   " bold", " italic", " oblique", " medium",
                   " regular", " light", " thin", " black",
                   " semibold", " extrabold"):
        if key.endswith(suffix):
            key = key[: -len(suffix)].strip()

    candidates = []
    for d in FONT_DIRS:
        if not d or not os.path.isdir(d):
            continue
        for root, _dirs, files in os.walk(d):
            for fn in files:
                if fn.lower().endswith((".ttf", ".ttc", ".otf")):
                    candidates.append(os.path.join(root, fn))

    # Exact family-prefix match first.
    for path in candidates:
        stem = os.path.splitext(os.path.basename(path))[0].lower()
        if stem.startswith(key):
            return path
    # Fuzzy: family name appears anywhere in the stem.
    for path in candidates:
        stem = os.path.splitext(os.path.basename(path))[0].lower()
        if key in stem:
            return path
    return None


def _load_font(family: str, size_px: int, bold: bool, italic: bool):
    """Load a Pillow font for *family* at *size_px*, falling back to default."""
    if size_px < 1:
        size_px = 1
    path = None
    # Build style-prefixed guesses so "DejaVu Sans" + bold tries
    # "DejaVu Sans Bold" first.
    style_guesses = []
    if bold and italic:
        style_guesses = [" Bold Italic", " BoldItalic", " Bold-Italic",
                         " Bold Italic "]
    elif bold:
        style_guesses = [" Bold", " Bold "]
    elif italic:
        style_guesses = [" Italic", " Italic "]
    for guess in style_guesses:
        path = _find_font_file(family + guess)
        if path:
            break
    if path is None:
        path = _find_font_file(family)
    if path is None:
        return ImageFont.load_default()
    try:
        return ImageFont.truetype(path, size=size_px)
    except Exception:
        return ImageFont.load_default()


class TextOverlayEffect(Effect):
    name = "text_overlay"

    def __init__(self):
        self.text = ""
        self.font_size = 32          # px
        self.color = (255, 255, 255) # RGB white
        self.font_family = ""        # "" = PIL default bitmap font
        self.bold = False
        self.italic = False
        self.shadow = False
        self.pos_x = 0               # frame-pixel offset from top-left
        self.pos_y = 0
        self._font = None
        self._font_key = None        # (family, size, bold, italic) cache key

    # -------------------------------------------------------------- setters

    def set_text(self, text: str):
        self.text = text if text is not None else ""

    def set_font_size(self, size: int):
        self.font_size = max(1, int(size))
        self._font = None  # force reload next frame

    def set_color(self, r: int, g: int, b: int):
        self.color = (int(r), int(g), int(b))

    def set_font_family(self, family: str):
        self.font_family = family if family else ""
        self._font = None

    def set_bold(self, bold: bool):
        self.bold = bool(bold)
        self._font = None

    def set_italic(self, italic: bool):
        self.italic = bool(italic)
        self._font = None

    def set_shadow(self, shadow: bool):
        self.shadow = bool(shadow)

    def set_position(self, x: float, y: float):
        """Set the text position in frame pixels (from the frame's top-left)."""
        self.pos_x = float(x)
        self.pos_y = float(y)

    # -------------------------------------------------------------- contract

    def _get_font(self):
        key = (self.font_family, self.font_size, self.bold, self.italic)
        if self._font is None or self._font_key != key:
            self._font = _load_font(self.font_family, self.font_size,
                                    self.bold, self.italic)
            self._font_key = key
        return self._font

    def apply(self, frame, background, person_mask, active, dt, raw_frame=None):
        if not active or not self.text:
            return frame

        img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(img)
        font = self._get_font()

        x = int(self.pos_x)
        y = int(self.pos_y)

        # Drop shadow first (simple offset halo), then the text on top.
        if self.shadow:
            draw.text((x + 2, y + 2), self.text, font=font, fill=(0, 0, 0))
        draw.text((x, y), self.text, font=font, fill=self.color)

        out = cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)
        return out
