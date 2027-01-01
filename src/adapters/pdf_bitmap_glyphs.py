"""Recover text painted by anonymous Type 3 bitmap masks."""
import re
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import pymupdf as fitz
from PIL import Image


_PDF_NUMBER = rb"[+-]?(?:\d+(?:\.\d*)?|\.\d+)"
GLYPH_METRICS = re.compile(rb"\s*" + rb"\s+".join([rb"(" + _PDF_NUMBER + rb")"] * 2 + [_PDF_NUMBER] * 4)
                           + rb"\s+d1\b\s*")
INLINE_MASK = re.compile(rb"\A" + rb"\s+".join([_PDF_NUMBER] * 6) + rb"\s+cm\s+BI\s+(.*?)\s+ID\s", re.S)


@dataclass(frozen=True)
class Glyph:
    text: str
    bbox: tuple[float, float, float, float]


def _anonymous_procs(document, xref):
    kind, value = document.xref_get_key(xref, "FontMatrix")
    identity = r"\[\s*1(?:\.0+)?\s+0(?:\.0+)?\s+0(?:\.0+)?\s+1(?:\.0+)?\s+0(?:\.0+)?\s+0(?:\.0+)?\s*\]"
    if kind != "array" or not re.fullmatch(identity, value):
        return {}
    kind, encoding = document.xref_get_key(xref, "Encoding")
    if kind == "xref":
        _, differences = document.xref_get_key(int(encoding.split()[0]), "Differences")
    else:
        _, differences = document.xref_get_key(xref, "Encoding/Differences")
    ordered = re.fullmatch(r"\[\s*0\s*((?:/a\d+\s*)+)\]", differences)
    if not ordered:
        return {}
    codes = list(map(int, re.findall(r"/a(\d+)", ordered[1])))
    # This identity encoding lets us associate trace indices with CharProcs.
    if codes != list(range(len(codes))):
        return {}
    kind, value = document.xref_get_key(xref, "CharProcs")
    if kind == "xref":
        value = document.xref_object(int(value.split()[0]), compressed=True)
    return {int(code): int(ref) for code, ref in re.findall(r"/a(\d+)\s+(\d+)\s+0\s+R", value)}


def _mask(scratch, program):
    metrics = GLYPH_METRICS.match(program)
    if not metrics:
        return None
    xmin, ymin, xmax, ymax = map(float, metrics[0].split()[2:6])
    body = program[metrics.end():].strip()
    image = INLINE_MASK.match(body)
    if not image or not body.endswith(b"\nEI"):
        return None
    header = image[1]
    width = re.search(rb"/(?:W|Width)\s+(\d+)\b", header)
    height = re.search(rb"/(?:H|Height)\s+(\d+)\b", header)
    if not (width and height and re.search(rb"/(?:F|Filter)\s*/(?:CCF|CCITTFaxDecode)\b", header)
            and re.search(rb"/(?:IM|ImageMask)\s+true\b", header)
            and re.search(rb"/(?:BPC|BitsPerComponent)\s+1\b", header)
            and re.search(rb"/K\s+-1\b", header) and re.search(rb"/BlackIs1\s+true\b", header)):
        return None
    w, h = int(width[1]), int(height[1])
    matrix = list(map(float, image[0].split(None, 6)[:6]))
    if not (0 < w <= 96 and 0 < h <= 96 and w * h <= 4096 and (xmax - xmin, ymax - ymin) == (w, h)
            and matrix == [w, 0, 0, h, xmin, ymin]):
        return None
    image_xref = scratch.get_new_xref()
    scratch.update_object(image_xref, f"<</Type/XObject/Subtype/Image/Width {w}/Height {h}"
                                    "/ColorSpace/DeviceGray/BitsPerComponent 1>>")
    scratch.update_stream(image_xref, body[image.end():-3], compress=False)
    scratch.xref_set_key(image_xref, "Filter", "/CCITTFaxDecode")
    scratch.xref_set_key(image_xref, "DecodeParms", f"<</K -1/Columns {w}/Rows {h}/BlackIs1 true>>")
    pixels = fitz.Pixmap(scratch, image_xref)
    return np.frombuffer(pixels.samples, np.uint8).reshape(h, w)[::-1] == 0, (xmin, ymin, xmax, ymax)


def _is_double_struck_one(mask):
    h, w = mask.shape
    if h < 24 or not .55 <= w / h <= .9:
        return False
    middle = mask[h // 3:3 * h // 4].mean(axis=0) > .9
    bounds = np.flatnonzero(np.diff(np.r_[False, middle, False]))
    if len(bounds) != 4:
        return False
    left, gap, right = np.diff(bounds) / w
    return (.07 <= left <= .2 and .1 <= gap <= .32 and .07 <= right <= .2
            and .23 <= bounds[0] / w <= .44 and .6 <= bounds[3] / w <= .85
            and mask[-max(2, h // 12):].mean(axis=1).max() >= .85
            and mask[h // 8:h // 3, :w // 4].any())


def _normalized(mask):
    ys, xs = np.where(mask)
    if not len(xs):
        return None
    ink = mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = ink.shape
    return w / h, np.asarray(Image.fromarray(ink).resize((40, 64), Image.Resampling.NEAREST))


@lru_cache(maxsize=1)
def _digit_shapes():
    shapes = defaultdict(list)
    with fitz.open() as doc:
        for font in ("helv", "hebo", "tiro", "tibo", "cour"):
            for char in "0123456789.-":
                page = doc.new_page(width=100, height=100)
                page.insert_text((10, 80), char, fontname=font, fontsize=72)
                pix = page.get_pixmap(colorspace=fitz.csGRAY)
                shapes[char].append(_normalized(np.frombuffer(pix.samples, np.uint8).reshape(100, 100) < 128))
    return shapes


def _digit(mask):
    shape = _normalized(mask)
    if shape is None:
        return ""
    aspect, ink = shape
    scores = []
    for char, templates in _digit_shapes().items():
        score = max((float((ink & glyph).sum() / (ink | glyph).sum())
                     for ratio, glyph in templates if min(aspect, ratio) >= .78 * max(aspect, ratio)), default=0)
        scores.append((score, char))
    first, second = sorted(scores, reverse=True)[:2]
    return first[1] if first[0] >= .82 and first[0] - second[0] >= .10 else ""


def _shape_maps(page, graphics):
    resources = defaultdict(set)
    for xref, _, kind, name, *_ in page.get_fonts(full=True):
        resources[name.split("+", 1)[-1]].add((xref, kind))
    if not any(kind == "Type3" for entries in resources.values() for _, kind in entries):
        return {}, {}, set()
    markers, numbers, spacers = {}, {}, set()
    with fitz.open() as scratch:
        for font, entries in resources.items():
            if len(entries) != 1:
                continue
            (xref, kind), = entries
            if kind != "Type3" or page.parent.xref_get_key(xref, "ToUnicode")[0] != "null":
                continue
            digits = {}
            for code, ref in _anonymous_procs(page.parent, xref).items():
                program = page.parent.xref_stream(ref) or b""
                metrics = GLYPH_METRICS.match(program)
                if metrics and not program[metrics.end():].strip():
                    spacers.add((font, code))
                try:
                    decoded = _mask(scratch, program)
                except (ValueError, RuntimeError):
                    continue
                if decoded is None:
                    continue
                mask, box = decoded
                if _is_double_struck_one(mask):
                    markers[font, code] = Glyph("𝟙", box)
                elif font in graphics and (char := _digit(mask)):
                    digits[font, code] = Glyph(char, box)
            # Drawing fonts can incidentally contain a dot or a dash. Require
            # several distinct digits before treating any masks as tick labels.
            if len({glyph.text for glyph in digits.values()} & set("0123456789")) >= 4:
                numbers.update(digits)
    return markers, numbers, spacers


def _positioned(glyph, origin, size):
    x, y = origin
    a, b, c, d = glyph.bbox
    return Glyph(glyph.text, (x + a * size, y + b * size, x + c * size, y + d * size))


def _bounds(boxes):
    return tuple((min if i < 2 else max)(box[i] for box in boxes) for i in range(4))


def _number_span(glyphs, font):
    if not glyphs or any(g is None for g in glyphs):
        return None
    value = "".join(g.text for g in glyphs)
    if not re.fullmatch(r"-?\d+(?:\.\d+)?", value):
        return None
    size = max(g.bbox[3] - g.bbox[1] for g in glyphs)
    boxes = [g.bbox for g in glyphs]
    if any(not (-.2 * size <= b[0] - a[2] <= .65 * size) for a, b in zip(boxes, boxes[1:])):
        return None
    baseline = max(g.bbox[3] for g in glyphs if g.text.isdigit())
    if any(abs((g.bbox[3] + (.36 * size if g.text == "-" else 0)) - baseline) > .22 * size for g in glyphs):
        return None
    return {"font": font, "size": size, "flags": 0, "ascender": 1.0, "descender": 0.0,
            "bbox": _bounds(boxes), "color": 0, "_bitmap_text": True,
            "chars": [{"c": g.text, "bbox": g.bbox, "origin": (g.bbox[0], g.bbox[3])} for g in glyphs]}


def _restore_marker(span, following, markers):
    if following is None or following["c"] != "[" or len(span["chars"]) != 1:
        return span
    char, = span["chars"]
    glyph = markers.get((span["font"], char["origin"]))
    if not glyph:
        return span
    x0, y0, x1, y1 = glyph.bbox
    x, y = following["origin"]
    height = y1 - y0
    if not (0 <= x - x1 <= .25 * height and abs(y1 - y) <= .2 * height):
        return span
    return {**span, "bbox": glyph.bbox, "size": height, "_bitmap_text": True,
            "chars": [{**char, "c": glyph.text, "bbox": glyph.bbox}]}


@dataclass
class BitmapText:
    markers: dict
    labels: list

    def apply(self, blocks):
        for block in blocks:
            for line in block.get("lines", ()):
                following = None
                for i in range(len(line["spans"]) - 1, -1, -1):
                    span = line["spans"][i]
                    line["spans"][i] = _restore_marker(span, following, self.markers)
                    following = next((c for c in span["chars"] if not c["c"].isspace()), following)
        for span in self.labels:
            box = span["bbox"]
            blocks.append({"type": 0, "bbox": box, "lines": [{"bbox": box, "spans": [span]}]})
        return blocks


def recover_bitmap_text(page, graphics):
    markers, numbers, spacers = _shape_maps(page, graphics)
    if not markers and not numbers:
        return None
    resolved, runs = {}, {}
    numeric_fonts = {font for font, _ in numbers}
    for span in page.get_texttrace():
        if span["dir"] != (1, 0) or not span["size"] > 0:
            continue
        font = span["font"]
        glyphs, positions = [], []
        for _, code, origin, _ in span["chars"]:
            key = font, code
            if key in markers:
                resolved[font, origin] = _positioned(markers[key], origin, span["size"])
            if font in numeric_fonts and key not in spacers:
                glyphs.append(_positioned(numbers[key], origin, span["size"]) if key in numbers else None)
                positions.append((font, round(span["size"], 3), code, *(round(v, 2) for v in origin)))
        if positions:
            runs.setdefault(frozenset(positions), (font, glyphs))
    # A PDF can paint parts of the same number again, for instance in the
    # foreground pass of a graph. A repeated fragment is not a second label.
    labels = [label for positions, (font, glyphs) in runs.items()
              if not any(positions < other for other in runs) and (label := _number_span(glyphs, font))]
    if resolved or labels:
        return BitmapText(resolved, labels)
    return None
