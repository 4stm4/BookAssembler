"""Recover named mathematical glyphs when a PDF's Unicode map omits them."""

import re
import unicodedata
from collections import defaultdict

import pymupdf as fitz


_MATH_FONT = re.compile(r"CM(?:EX|SY)\d+(?:~[0-9a-f]+)?\Z", re.I)
_SIZES = re.compile(r"(?:bigg?|display|text)\Z", re.I)
_MATH_NAMES = {
    "parenleft": "(", "parenright": ")", "bracketleft": "[", "bracketright": "]",
    "braceleft": "{", "braceright": "}", "angbracketleft": "⟨", "angbracketright": "⟩",
    "ceilingleft": "⌈", "ceilingright": "⌉", "floorleft": "⌊", "floorright": "⌋",
    "slash": "/", "backslash": "\\", "radical": "√", "summation": "∑", "product": "∏",
    "coproduct": "∐", "integral": "∫", "vextendsingle": "│", "lessequal": "≤",
    "parenlefttp": "⎛", "parenleftex": "⎜", "parenleftbt": "⎝",
    "parenrighttp": "⎞", "parenrightex": "⎟", "parenrightbt": "⎠",
    "bracketlefttp": "⎡", "bracketleftex": "⎢", "bracketleftbt": "⎣",
    "bracketrighttp": "⎤", "bracketrightex": "⎥", "bracketrightbt": "⎦",
    "bracelefttp": "⎧", "braceleftmid": "⎨", "braceleftbt": "⎩", "braceex": "⎪",
    "bracerighttp": "⎫", "bracerightmid": "⎬", "bracerightbt": "⎭",
}


def damaged_text(text: str) -> bool:
    return any(char == "\ufffd" or char not in "\n\r\t" and unicodedata.category(char) in {"Cc", "Co"}
               for char in text)


def _recover_names(page) -> dict:
    xrefs = defaultdict(set)
    for xref, extension, kind, base, *_ in page.get_fonts(full=True):
        name = base.split("+", 1)[-1]
        if kind == "Type1" and extension in {"cff", "pfa", "pfb"} and _MATH_FONT.fullmatch(name):
            xrefs[name].add(xref)
    if not xrefs:
        return {}

    fonts = {}
    values = defaultdict(set)
    for span in page.get_texttrace():
        name = span["font"]
        if len(xrefs.get(name, ())) != 1:
            continue
        for code, glyph, origin, _ in span["chars"]:
            char = chr(code)
            if not damaged_text(char):
                continue
            if name not in fonts:
                try:
                    fonts[name] = fitz.Font(fontbuffer=page.parent.extract_font(next(iter(xrefs[name])))[3])
                except (ValueError, RuntimeError):
                    fonts[name] = None
            font = fonts[name]
            if font is not None and 0 < glyph < font.glyph_count:
                glyph_name = fitz.mupdf.fz_get_glyph_name2(font.this, glyph)
                replacement = _MATH_NAMES.get(_SIZES.sub("", glyph_name)) if glyph_name else None
                values[name, origin, char].add(replacement)
    return {key: next(iter(matches)) for key, matches in values.items() if len(matches) == 1 and None not in matches}


def text_blocks(page, flags: int) -> list[dict]:
    blocks = page.get_text("dict", flags=flags)["blocks"]
    if not any(damaged_text(span["text"]) for block in blocks for line in block.get("lines", ())
               for span in line["spans"] if _MATH_FONT.fullmatch(span["font"])):
        return blocks
    replacements = _recover_names(page)
    if not replacements:
        return blocks
    blocks = page.get_text("rawdict", flags=flags)["blocks"]
    for block in blocks:
        for line in block.get("lines", ()):
            for span in line["spans"]:
                span["text"] = "".join(replacements.get((span["font"], char["origin"], char["c"]), char["c"])
                                       for char in span.pop("chars"))
    return blocks
