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


_GlyphKey = tuple[str, tuple[float, float], str]
_RADICAL_PARTS = {"radicaltp": "T", "radicalvertex": "V", "radicalbt": "B"}
_OVERBRACE_PARTS = {"bracehtipdownleft": "L", "bracehtipupright": "U",
                    "bracehtipupleft": "V", "bracehtipdownright": "R"}


def _recover_names(page) -> dict[_GlyphKey, tuple[str, float]]:
    resources = defaultdict(set)
    for xref, extension, kind, base, *_ in page.get_fonts(full=True):
        name = base.split("+", 1)[-1]
        if _MATH_FONT.fullmatch(name):
            resources[name].add((xref, extension, kind))
    if not resources:
        return {}

    fonts = {}
    glyph_names = {}
    values = defaultdict(set)
    for span in page.get_texttrace():
        name = span["font"]
        if name not in resources:
            continue
        if name not in fonts:
            try:
                fonts[name] = [fitz.Font(fontbuffer=page.parent.extract_font(xref)[3])
                               for xref, extension, kind in resources[name]
                               if kind == "Type1" and extension in {"cff", "pfa", "pfb"}]
            except (ValueError, RuntimeError):
                fonts[name] = []
        if len(fonts[name]) != len(resources[name]):
            continue
        for code, glyph, origin, _ in span["chars"]:
            char = chr(code)
            if not damaged_text(char):
                continue
            key = name, glyph
            if key not in glyph_names:
                # The text trace contains a PostScript name and a glyph index,
                # but cannot identify which same-named resource drew it.
                names = {_SIZES.sub("", fitz.mupdf.fz_get_glyph_name2(font.this, glyph) or "")
                         if 0 < glyph < font.glyph_count else "" for font in fonts[name]}
                glyph_names[key] = next(iter(names)) if len(names) == 1 and "" not in names else None
            resolved = glyph_names[key]
            values[name, origin, char].add((resolved, span.get("size", 0)) if resolved else None)
    return {key: next(iter(matches)) for key, matches in values.items() if len(matches) == 1 and None not in matches}


def _composite_math(names):
    radicals = defaultdict(list)
    overbraces = defaultdict(list)
    for key, (name, size) in names.items():
        font, (x, y), _ = key
        if size > 0 and name in _RADICAL_PARTS:
            radicals[font, x, size].append((y, _RADICAL_PARTS[name], key))
        elif size > 0 and name in _OVERBRACE_PARTS:
            overbraces[font, size].append((y, x, _OVERBRACE_PARTS[name], key))

    for (_, _, size), parts in radicals.items():
        parts.sort()
        for match in re.finditer(r"TV*B", "".join(part[1] for part in parts)):
            group = parts[match.start():match.end()]
            if all(.4 * size <= b[0] - a[0] <= .8 * size for a, b in zip(group, group[1:])):
                # The last stem sits on the row of the operand. The bottom
                # hook often shares a source line with the denominator.
                yield "√", group[-2][2], [part[2] for part in group]

    for (_, size), parts in overbraces.items():
        rows = []
        for part in sorted(parts):
            if not rows or part[0] - rows[-1][0][0] > .02 * size:
                rows.append([])
            rows[-1].append(part)
        for row in rows:
            by_x = sorted((x, kind, key) for _, x, kind, key in row)
            for match in re.finditer("LUVR", "".join(part[1] for part in by_x)):
                left, middle_left, middle_right, right = by_x[match.start():match.end()]
                if (.35 * size < middle_right[0] - middle_left[0] < .55 * size
                        and abs((middle_left[0] - left[0]) - (right[0] - middle_right[0])) < .1 * size):
                    yield "⏞", middle_left[2], [part[2] for part in (left, middle_left, middle_right, right)]


def _apply_math_names(blocks: list[dict], names) -> list[dict]:
    chars = {(span["font"], char["origin"], char["c"]): char for block in blocks for line in block.get("lines", ())
             for span in line["spans"] for char in span["chars"] if damaged_text(char["c"])}
    names = {key: value for key, value in names.items() if key in chars}
    composites = {}
    for text, anchor, keys in _composite_math(names):
        composites.update((key, ("", None)) for key in keys)
        composites[anchor] = text, _span_bounds([chars[key] for key in keys])

    def restore_span(span):
        letters = []
        geometry_changed = False
        for char in span.pop("chars"):
            key = span["font"], char["origin"], char["c"]
            if key in composites:
                geometry_changed = True
                text, box = composites[key]
                if text:
                    letters.append({"c": text, "bbox": box})
            else:
                value = _MATH_NAMES.get(names[key][0], char["c"]) if key in names else char["c"]
                letters.append({**char, "c": value})
        if geometry_changed and not letters:
            return False
        span["text"] = "".join(char["c"] for char in letters)
        if geometry_changed:
            span["bbox"] = _span_bounds(letters)
        return True

    clean = []
    for block in blocks:
        if "lines" not in block:
            clean.append(block)
            continue
        original = [line.get("bbox") for line in block["lines"]]
        lines = []
        for line in block["lines"]:
            before = [span.get("bbox") for span in line["spans"]]
            spans = [span for span in line["spans"] if restore_span(span)]
            if not spans:
                continue
            line["spans"] = spans
            if before != [span.get("bbox") for span in spans]:
                line["bbox"] = _span_bounds(spans)
            lines.append(line)
        if lines:
            if [line.get("bbox") for line in lines] != original:
                block["bbox"] = _span_bounds(lines)
            block["lines"] = lines
            clean.append(block)
    return clean


def text_blocks(page, flags: int) -> list[dict]:
    graphics = drawing_fonts(page)
    blocks = _omit_drawing_spans(page.get_text("dict", flags=flags)["blocks"], graphics)
    if not any(damaged_text(span["text"]) for block in blocks for line in block.get("lines", ())
               for span in line["spans"] if _MATH_FONT.fullmatch(span["font"])):
        return blocks
    names = _recover_names(page)
    if not names:
        return blocks
    blocks = _omit_drawing_spans(page.get_text("rawdict", flags=flags)["blocks"], graphics)
    return _apply_math_names(blocks, names)
