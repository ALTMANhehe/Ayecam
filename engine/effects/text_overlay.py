"""Text Overlay effect for Ayecam.

Draws a line of text over the live camera preview, on top of all other
effects (highest application priority). Supports:

* arbitrary text content
* font size (px), resizable by dragging the corner handles on the preview
* text color (RGB)
* font family chosen from installed TTF/OTF fonts (see ``available_fonts``)
* bold / italic (uses real style files when available, synthesizes otherwise)
* drop shadow (simple offset black halo)
* position (X/Y offset in frame pixels, measured from the frame's top-left)

The text is rendered with Pillow and alpha-blended onto the BGR frame so it
appears over everything, including the Add PNG and face overlays. The current
text bounding box is exposed as ``self.text_bbox`` so the preview can draw
resize handles and hit-test drags.

Plugin contract (see effects/__init__.py)::

    class TextOverlayEffect(Effect):
        name = "text_overlay"

        def apply(self, frame, background, person_mask, active, dt,
                  raw_frame=None) -> np.ndarray:
            ...
"""

import os
import re

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from engine.effects.base import Effect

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

# Fonts that are pictograms / icons / emoji rather than readable text.
_SKIP_WORDS = (
    "emoji", "icon", "symbol", "dingbat", "nerdfont", "nerd font",
    "fontawesome", "devicons", "webdings", "wingdings", "material",
)

_STYLE_TOKENS = {
    "bold": {"bold", "bd", "black", "heavy", "extrabold", "ultrabold",
             "semibold", "demibold", "bolditalic", "boldoblique", "bdital",
             "bdita", "bi"},
    "italic": {"italic", "oblique", "ita", "ital", "it", "bolditalic",
               "boldoblique", "bdital", "bdita", "bi"},
}

# Suffixes stripped from a filename stem to derive the family name.
_STYLE_WORDS = (
    "BoldItalic", "BoldOblique", "ItalicBold", "ObliqueBold",
    "ExtraBold", "UltraBold", "SemiBold", "DemiBold",
    "ExtraLight", "UltraLight", "SemiLight", "Bold", "Black", "Heavy",
    "Medium", "Italic", "Oblique", "Light", "Thin", "Regular", "Roman",
    "Condensed", "Narrow", "Extended", "BdItal", "BdIta", "Ital",
    "Book", "Bd", "BI", "It",
)
_STYLE_SUFFIX_RE = re.compile(
    r"(?:[-_\s]|(?<=[a-z0-9]))(?:" + "|".join(_STYLE_WORDS) + r")(?=$|[-_\s]|[A-Z])")


def _style_score(fn: str, style: str) -> tuple:
    """Lower is better: prefer plain Regular/Bold/Italic files over variants."""
    low = fn.lower()
    penalty = 0
    if style == "regular":
        penalty += 0 if "regular" in low else 2
    else:
        for extra in ("condensed", "narrow", "extended", "semibold",
                      "extrabold", "ultrabold", "light", "thin", "black"):
            if extra in low:
                penalty += 1
    return (penalty, len(fn), low)

_FONT_CACHE = None


def _pretty_family(stem: str) -> str:
    """Turn 'DejaVuSans-Bold' (already stripped) into 'DejaVu Sans'."""
    s = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", stem)
    s = re.sub(r"([A-Z])([A-Z][a-z])", r"\1 \2", s)
    s = re.sub(r"[-_]+", " ", s).strip()
    return s.replace("Deja Vu", "DejaVu")


def _family_and_style(filename: str):
    """Return (display_family, style_key) for a font file, or (None, None).

    style_key is one of 'regular', 'bold', 'italic', 'bold_italic'.
    """
    stem = os.path.splitext(filename)[0]
    tokens = set(re.split(r"[^A-Za-z0-9]+", stem.lower()))
    # Split camelCase words too so 'VeraBd' -> {'vera', 'bd'}.
    tokens |= set(re.split(r"[^A-Za-z0-9]+",
                           re.sub(r"([a-z])([A-Z])", r"\1 \2", stem).lower()))
    has_bold = bool(tokens & _STYLE_TOKENS["bold"])
    has_italic = bool(tokens & _STYLE_TOKENS["italic"])
    style = ("bold_italic" if has_bold and has_italic else
             "bold" if has_bold else
             "italic" if has_italic else "regular")
    family_stem = stem
    while True:
        new_stem = _STYLE_SUFFIX_RE.sub("", family_stem)
        if new_stem == family_stem:
            break
        family_stem = new_stem
    family = _pretty_family(family_stem.strip(" -_"))
    if not family:
        family = _pretty_family(stem)
    return family, style


def discover_fonts(force: bool = False) -> dict:
    """Map display family name -> {'regular'|'bold'|'italic'|'bold_italic': path}.

    Results are cached; pass ``force=True`` to rescan font directories.
    """
    global _FONT_CACHE
    if _FONT_CACHE is not None and not force:
        return _FONT_CACHE
    found = {}
    for d in FONT_DIRS:
        if not d or not os.path.isdir(d):
            continue
        for root, _dirs, files in os.walk(d):
            for fn in sorted(files):
                if not fn.lower().endswith((".ttf", ".ttc", ".otf")):
                    continue
                low = fn.lower()
                if any(w in low for w in _SKIP_WORDS):
                    continue
                family, style = _family_and_style(fn)
                if not family:
                    continue
                entry = found.setdefault(family, {})
                # Prefer plainer style files (Regular over Light, Bold over
                # ExtraBold, etc.), then shorter names.
                if style not in entry or _style_score(fn, style) < _style_score(
                        os.path.basename(entry[style]), style):
                    entry[style] = os.path.join(root, fn)
    # Ensure every family has a 'regular' entry so it can always be rendered.
    for entry in found.values():
        if "regular" not in entry:
            entry["regular"] = (entry.get("bold") or entry.get("italic")
                                or entry.get("bold_italic"))
    _FONT_CACHE = found
    return found


def available_fonts() -> list:
    """Sorted list of installed font family names suitable for text overlay."""
    return sorted(discover_fonts().keys(), key=lambda s: s.lower())


def _default_font_path():
    fonts = discover_fonts()
    for preferred in ("DejaVu Sans", "Liberation Sans", "Arial",
                      "Adwaita Sans", "Noto Sans", "Open Sans"):
        if preferred in fonts:
            return fonts[preferred]["regular"]
    for entry in fonts.values():
        if entry.get("regular"):
            return entry["regular"]
    return None


def _load_font(family: str, size_px: int, bold: bool, italic: bool):
    """Return (PIL_font, path_or_None, synth_bold, synth_italic).

    Uses a real Bold/Italic font file when the selected family provides one;
    otherwise marks the missing style for synthesis during rendering.
    """
    if size_px < 1:
        size_px = 1
    fonts = discover_fonts()
    entry = fonts.get(family) if family else None
    if entry is None:
        # Legacy settings may hold a partial/typed font name: try an exact
        # case-insensitive match, then fall back to the default font.
        if family:
            for name, cand in fonts.items():
                if name.lower() == family.strip().lower():
                    entry = cand
                    break
        if entry is None:
            path = _default_font_path()
            entry = {"regular": path} if path else {}
    key = ("bold_italic" if bold and italic else
           "bold" if bold else
           "italic" if italic else "regular")
    path = entry.get(key)
    synth_bold = bool(bold and not (path or (bold and entry.get("bold_italic") and italic)))
    synth_italic = bool(italic and not path)
    if not path:
        path = entry.get("regular")
    if path:
        try:
            return ImageFont.truetype(path, size=size_px), path, synth_bold, synth_italic
        except Exception:
            pass
    try:
        return ImageFont.load_default(size=size_px), None, synth_bold, synth_italic
    except TypeError:  # Pillow < 10.1
        return ImageFont.load_default(), None, synth_bold, synth_italic


def _make_text_layer(text, font, color, stroke, italic_shear, align='left'):
    """Render *text* onto a tight RGBA layer, optionally synthesizing italic."""
    probe = Image.new("RGBA", (1, 1))
    pd = ImageDraw.Draw(probe)
    bbox = pd.textbbox((0, 0), text, font=font, stroke_width=stroke, align=align)
    pad = max(4, (stroke or 0) + 2)
    w = max(1, int(bbox[2] - bbox[0]) + 2 * pad)
    h = max(1, int(bbox[3] - bbox[1]) + 2 * pad)
    layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    draw.text((pad - bbox[0], pad - bbox[1]), text, font=font,
              fill=(color[0], color[1], color[2], 255),
              stroke_width=stroke,
              stroke_fill=(color[0], color[1], color[2], 255),
              align=align)
    if italic_shear > 0:
        # x_in = x_out + shear*y_out  -> bottom shifts right (leans left at top)
        # x_in = x_out - shear*y_out + shear*h -> top shifts right (true italic)
        extra = int(h * italic_shear) + 2
        layer = layer.transform(
            (w + extra, h), Image.Transform.AFFINE,
            (1, italic_shear, -italic_shear * h, 0, 1, 0),
            resample=Image.Resampling.BICUBIC)
    return layer


def _paste_rgba(base: Image.Image, layer: Image.Image, x: int, y: int):
    """Alpha-composite *layer* onto *base* at (x, y), clipping off-frame areas."""
    bw, bh = base.size
    sx0, sy0 = max(0, -x), max(0, -y)
    dx0, dy0 = max(0, x), max(0, y)
    sx1 = min(layer.width, bw - x)
    sy1 = min(layer.height, bh - y)
    if sx1 <= sx0 or sy1 <= sy0:
        return
    base.alpha_composite(layer.crop((sx0, sy0, sx1, sy1)), (dx0, dy0))


class TextOverlayEffect(Effect):
    name = "text_overlay"

    def __init__(self):
        self.text = ""
        self.font_size = 32          # px
        self.color = (255, 255, 255) # RGB white
        self.font_family = ""        # "" = default font
        self.bold = False
        self.italic = False
        self.shadow = False
        self.align = "left"  # left|center|right
        self.pos_x = 0               # frame-pixel offset from top-left
        self.pos_y = 0
        self.text_bbox = None        # (x0, y0, x1, y1) clipped to frame
        self.text_rect = None        # (x0, y0, x1, y1) unclipped text layer
        self._font = None
        self._font_key = None        # (family, size, bold, italic) cache key

    # -------------------------------------------------------------- setters

    def set_text(self, text: str):
        self.text = text if text is not None else ""

    def set_font_size(self, size: int):
        self.font_size = max(4, min(512, int(size)))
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

    def set_align(self, align: str):
        a = str(align or "left").lower()
        if a not in ("left", "center", "right"):
            a = "left"
        self.align = a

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
            self.text_bbox = None
            self.text_rect = None
            return frame

        img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).convert("RGBA")
        font, _path, synth_bold, synth_italic = self._get_font()
        stroke = max(1, self.font_size // 16) if synth_bold else 0
        shear = 0.22 if synth_italic else 0.0

        layer = _make_text_layer(self.text, font, self.color, stroke, shear, self.align)
        # Alignment anchors the text layer relative to pos_x so single-line
        # text visibly shifts: left -> pos_x is the left edge, center -> pos_x
        # is the centre, right -> pos_x is the right edge.
        if self.align == "center":
            x = int(round(self.pos_x - layer.width / 2.0))
        elif self.align == "right":
            x = int(round(self.pos_x - layer.width))
        else:
            x = int(round(self.pos_x))
        y = int(round(self.pos_y))

        if self.shadow:
            shadow_layer = _make_text_layer(
                self.text, font, (0, 0, 0), stroke, shear, self.align)
            # Darken the shadow layer
            r, g, b, a = shadow_layer.split()
            shadow_layer = Image.merge("RGBA", (r.point(lambda v: 0),
                                                 g.point(lambda v: 0),
                                                 b.point(lambda v: 0),
                                                 a.point(lambda v: v * 3 // 4)))
            _paste_rgba(img, shadow_layer, x + 2, y + 2)
        _paste_rgba(img, layer, x, y)

        fh, fw = frame.shape[:2]
        self.text_rect = (x, y, x + layer.width, y + layer.height)
        bx0, by0 = max(0, x), max(0, y)
        bx1, by1 = min(fw, x + layer.width), min(fh, y + layer.height)
        self.text_bbox = (bx0, by0, bx1, by1) if bx1 > bx0 and by1 > by0 else None

        out = cv2.cvtColor(np.asarray(img.convert("RGB")), cv2.COLOR_RGB2BGR)
        return out
