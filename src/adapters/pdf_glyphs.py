"""Distinguish native PDF text from drawing glyphs and recover named math glyphs."""

import re
import unicodedata
from collections import defaultdict

import pymupdf as fitz


_MATH_FONT = re.compile(r"CM(?:EX|SY)\d+(?:~[0-9a-f]+)?\Z", re.I)
_PICTURE_FONT = re.compile(r"(?:LINE|LCIRCLE)W?10(?:~[0-9a-f]+)?\Z", re.I)
_ANONYMOUS_GLYPH = re.compile(r"a\d+\Z")
_SIZES = re.compile(r"(?:bigg?|display|text)\Z", re.I)
_CHAR_PROC = re.compile(r"/a\d+\s+(\d+)\s+0\s+R\s*")
_PDF_NUMBER = rb"[+-]?(?:\d+(?:\.\d*)?|\.\d+)"
_GLYPH_METRICS = re.compile(rb"\s*" + rb"\s+".join([rb"(" + _PDF_NUMBER + rb")"] * 2 + [_PDF_NUMBER] * 4)
                            + rb"\s+d1\b\s*")
_INLINE_MASK = re.compile(rb"\A" + rb"\s+".join([_PDF_NUMBER] * 6) + rb"\s+cm\s+BI\s+(.*?)\s+ID\s", re.S)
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


def _draws_image_masks(document, xref: int) -> bool:
    if document.xref_get_key(xref, "ToUnicode")[0] != "null":
        return False
    kind, procs = document.xref_get_key(xref, "CharProcs")
    if kind == "xref":
        procs = document.xref_object(int(procs.split()[0]), compressed=True)
    elif kind != "dict":
        return False
    refs = _CHAR_PROC.findall(procs)
    if not refs or _CHAR_PROC.sub("", procs).strip() != "<<>>":
        return False
    painted = 0
    for ref in refs:
        program = document.xref_stream(int(ref)) or b""
        if not (metrics := _GLYPH_METRICS.match(program)):
            return False
        body = program[metrics.end():].strip()
        if not body:
            continue  # An empty glyph can advance to the next tile.
        image = _INLINE_MASK.match(body)
        if (any(float(value) != 0 for value in metrics.groups()) or not image or not body.endswith(b"\nEI")
                or not re.search(rb"/(?:IM|ImageMask)\s+true\b", image[1])
                or not re.search(rb"/(?:BPC|BitsPerComponent)\s+1\b", image[1])):
            return False
        painted += 1
    return painted >= 2


def _draws_tex_picture(document, xref: int) -> bool:
    if document.xref_get_key(xref, "ToUnicode")[0] != "null":
        return False
    try:
        font = fitz.Font(fontbuffer=document.extract_font(xref)[3])
    except (ValueError, RuntimeError):
        return False
    return font.glyph_count > 1 and all(
        _ANONYMOUS_GLYPH.fullmatch(fitz.mupdf.fz_get_glyph_name2(font.this, glyph) or "")
        for glyph in range(1, font.glyph_count)
    )


def drawing_fonts(page) -> set[str]:
    """Identify embedded fonts whose glyphs are PDF drawing instructions."""
    resources = defaultdict(set)
    for xref, extension, kind, base, *_ in page.get_fonts(full=True):
        resources[base.split("+", 1)[-1]].add((xref, extension, kind))
    graphics = set()
    for name, fonts in resources.items():
        if len(fonts) != 1:
            continue
        xref, extension, kind = next(iter(fonts))
        if kind == "Type3" and _draws_image_masks(page.parent, xref):
            graphics.add(name)
        elif (kind == "Type1" and extension in {"cff", "pfa", "pfb"} and _PICTURE_FONT.fullmatch(name)
              and _draws_tex_picture(page.parent, xref)):
            graphics.add(name)
    return graphics


def _span_bounds(items):
    boxes = [item["bbox"] for item in items]
    return min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes)


def _omit_drawing_spans(blocks: list[dict], fonts: set[str]) -> list[dict]:
    if not fonts:
        return blocks
    clean = []
    for block in blocks:
        if block["type"] != 0:
            clean.append(block)
            continue
        lines = []
        changed = False
        for line in block["lines"]:
            spans = [span for span in line["spans"] if span["font"] not in fonts]
            if len(spans) == len(line["spans"]):
                lines.append(line)
            else:
                changed = True
                if spans:
                    lines.append({**line, "spans": spans, "bbox": _span_bounds(spans)})
        if lines:
            clean.append({**block, "lines": lines, "bbox": _span_bounds(lines)} if changed else block)
    return clean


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
    graphics = drawing_fonts(page)
    blocks = _omit_drawing_spans(page.get_text("dict", flags=flags)["blocks"], graphics)
    if not any(damaged_text(span["text"]) for block in blocks for line in block.get("lines", ())
               for span in line["spans"] if _MATH_FONT.fullmatch(span["font"])):
        return blocks
    replacements = _recover_names(page)
    if not replacements:
        return blocks
    blocks = _omit_drawing_spans(page.get_text("rawdict", flags=flags)["blocks"], graphics)
    for block in blocks:
        for line in block.get("lines", ()):
            for span in line["spans"]:
                span["text"] = "".join(replacements.get((span["font"], char["origin"], char["c"]), char["c"])
                                       for char in span.pop("chars"))
    return blocks
