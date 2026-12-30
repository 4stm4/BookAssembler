"""Recover two-dimensional arithmetic lost when Tesseract flattens a scan."""

from __future__ import annotations

import re
from dataclasses import dataclass, field, replace
from difflib import SequenceMatcher
from statistics import median
from xml.etree import ElementTree

import cv2
import numpy as np

Box = tuple[int, int, int, int]
_OPERATORS = frozenset("=+−—-*/×÷^")
_POWER_BASES = frozenset("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZахувсертокмАХУВСЕРТОКМ0123456789)")
_SUPER = str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹")
_AMBIGUOUS_EXPONENT = frozenset("0123456789*?°'’\"”®^")
_ALGEBRA_OPERAND = re.compile(
    r"(?<![^\W\d_])[a-zахувсертокм](?:[0-9⁰¹²³⁴⁵⁶⁷⁸⁹?°'’*]{0,2})?(?![^\W\d_])", re.I,
)
_UNIT = re.compile(r"(?:\d[,.\d]* |млн\. |г/)([скcхxk][мm]|м)([°'’‘.,]?)", re.I)
_CHOICE_MARK = re.compile(r"^[а-яёa-z60]\)$", re.I)
_DISPLAY_PROSE = re.compile(r"[а-яё]{4,}|\b(?:при|что|если|то|это)\b", re.I)
_DISPLAY_VARIABLES = re.compile(r"[a-zA-ZахусреокмвАХУСРЕОКМВНТ]+")


def math_line(text: str) -> bool:
    operators = sum(c in _OPERATORS for c in text)
    if operators < 2:
        return False
    if sum(c.isdecimal() for c in text) >= 3:
        return True
    # In literal algebra the only digits may be the exponents that OCR
    # confused with punctuation. Require mathematical punctuation and
    # more than one short variable, not isolated letters in prose.
    return any(c in text for c in "=+−*^") and len(_ALGEBRA_OPERAND.findall(text)) >= 2


def has_math_layout(lines: list[dict]) -> bool:
    return sum(math_line(line["text"]) for line in lines) >= 5


def merge_math_lines(standard: list[dict], detail: list[dict]) -> list[dict]:
    """Use detail only for a matching line that gains verified math symbols."""
    out = []
    used = set()
    for line in standard:
        x0, y0, x1, y1 = line["bbox"]
        counts = line.get("math_repairs", (0, 0))
        match = None
        for index, candidate in enumerate(detail):
            if index in used:
                continue
            observed = candidate["math_repairs"]
            if observed == counts or any(new < old for new, old in zip(observed, counts, strict=True)):
                continue
            a, b, c, d = candidate["bbox"]
            overlap_x = min(x1, c) - max(x0, a)
            overlap_y = min(y1, d) - max(y0, b)
            if overlap_x < .85 * max(x1 - x0, c - a) or overlap_y < .65 * max(y1 - y0, d - b):
                continue
            similarity = SequenceMatcher(None, line["text"], candidate["text"], autojunk=False).ratio()
            if similarity >= .70 and (match is None or similarity > match[0]):
                match = similarity, index, candidate
        if match:
            _, index, candidate = match
            used.add(index)
            line = {**line, "text": candidate["text"], "math_repairs": candidate["math_repairs"]}
            if "source_words" in candidate:
                line["source_words"] = candidate["source_words"]
            else:
                line.pop("source_words", None)
        out.append(line)
    return out


@dataclass(frozen=True)
class Glyph:
    text: str
    box: Box
    at: int
    confidence: float


@dataclass(frozen=True)
class Line:
    text: str
    box: Box
    glyphs: list[Glyph]
    words: list[tuple[str, Box]] = field(default_factory=list)


def _box(value: str, key: str) -> Box | None:
    match = re.search(rf"(?:^|;\s*){key} (\d+) (\d+) (\d+) (\d+)", value)
    return tuple(map(int, match.groups())) if match else None


def hocr_lines(markup: bytes) -> list[Line]:
    document = ElementTree.fromstring(markup)
    lines = []
    for element in document.iter():
        if element.get("class") != "ocr_line":
            continue
        text, glyphs, words = "", [], []
        for word in element.iter():
            if word.get("class") != "ocrx_word":
                continue
            box = _box(word.get("title", ""), "bbox")
            chars = [child for child in word.iter() if child.get("class") == "ocrx_cinfo"]
            value = "".join("".join(child.itertext()).strip() for child in chars) or "".join(word.itertext()).strip()
            if not box or not value:
                continue
            if text:
                text += " "
            at = len(text)
            for char in chars:
                info = char.get("title", "")
                char_box = _box(info, "x_bboxes")
                confidence = re.search(r"x_conf ([\d.]+)", info)
                symbol = "".join(char.itertext()).strip()
                if char_box and confidence and symbol:
                    glyphs.append(Glyph(symbol, char_box, at, float(confidence[1])))
                at += len(symbol)
            text += value
            words.append((value, box))
        if text:
            boxes = [box for _, box in words]
            line_box = (min(b[0] for b in boxes), min(b[1] for b in boxes),
                        max(b[2] for b in boxes), max(b[3] for b in boxes))
            lines.append(Line(text, line_box, glyphs, words))
    return lines


def positioned_math_words(words: list[tuple[str, Box]], text: str) -> list[tuple[str, Box]]:
    """Keep independently positioned words after the glyph-level math edits."""
    before = [word for word, _ in words]
    after = text.split()
    out = []
    for op, a, b, c, d in SequenceMatcher(None, before, after, autojunk=False).get_opcodes():
        if op == "equal" or (op == "replace" and b - a == d - c):
            out.extend((value, box) for value, (_, box) in zip(after[c:d], words[a:b], strict=True))
        elif op == "replace":
            boxes = [box for _, box in words[a:b]]
            out.append((" ".join(after[c:d]), (min(box[0] for box in boxes), min(box[1] for box in boxes),
                                               max(box[2] for box in boxes), max(box[3] for box in boxes))))
        elif op == "insert":
            # A glyph which was absent from OCR has no independent word
            # box. Preserve the line box for this exceptional line.
            return []
    return out


def _equation_score(text: str) -> int:
    terms = _DISPLAY_VARIABLES.findall(text)
    return (2 * sum(mark in "=+−—-×·" for mark in text)
            - 3 * abs(text.count("(") - text.count(")"))
            - 2 * len(re.findall(r"[+−—-]{2,}|[‘«#_!|]", text))
            - 2 * sum(len(term) >= 4 for term in terms))


def reread_equations(gray: np.ndarray, lines: list[Line], read) -> list[Line]:
    """Check damaged display equations with a single-line Latin OCR pass."""
    output = []
    for line in lines:
        words = line.words
        prefix = words[0] if len(words) > 1 and _CHOICE_MARK.fullmatch(words[0][0]) else None
        value = line.text[len(prefix[0]) + 1:] if prefix else line.text
        x0, y0, x1, y1 = line.box
        height = y1 - y0
        if (len(value) < 9 or _DISPLAY_PROSE.search(value)
                or sum(char in "=+−—-" for char in value) < 2 or height < 8):
            output.append(line)
            continue
        if prefix:
            x0 = prefix[1][2] + 1
        # A repeated edge stroke is often joined to the last word as I/|.
        # Leave off such a mark only when there is a wide empty gap before it.
        if len(words) >= 3 and words[-1][0] in {"I", "i", "|", "||"} and words[-1][1][0] > .94 * gray.shape[1]:
            if words[-1][1][0] - words[-2][1][2] >= 2 * height:
                x1 = words[-2][1][2]
        pad = max(2, round(.25 * height))
        left, top = max(0, x0 - (0 if prefix else pad)), max(0, y0 - pad)
        clip = gray[top:y1 + pad, left:x1 + pad]
        if not clip.size:
            output.append(line)
            continue
        binary = cv2.adaptiveThreshold(clip, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 11)
        margin = 12
        candidate = read(cv2.copyMakeBorder(binary, margin, margin, margin, margin, cv2.BORDER_CONSTANT, value=255))
        if (candidate is None or _DISPLAY_PROSE.search(candidate.text) or len(candidate.text) < .8 * len(value)
                or candidate.box[2] - candidate.box[0] < .79 * (x1 - x0)
                or _equation_score(candidate.text) < _equation_score(value) + 3):
            output.append(line)
            continue

        def box_at(box):
            a, b, c, d = box
            return left + a - margin, top + b - margin, left + c - margin, top + d - margin

        offset = len(prefix[0]) + 1 if prefix else 0
        glyphs = [g for g in line.glyphs if prefix and g.at < offset]
        glyphs.extend(replace(g, box=box_at(g.box), at=g.at + offset) for g in candidate.glyphs)
        positioned = ([prefix] if prefix else []) + [(word, box_at(box)) for word, box in candidate.words]
        a, b, c, d = box_at(candidate.box)
        if prefix:
            a, b, d = prefix[1][0], min(b, prefix[1][1]), max(d, prefix[1][3])
        output.append(Line((prefix[0] + " " if prefix else "") + candidate.text,
                           (a, b, c, d), glyphs, positioned))
    return output


def _display_groups(lines, left, right):
    width = right - left
    candidates = [line for line in lines if left + .10 * width <= line["bbox"][0]
                  and line["bbox"][2] <= right - .06 * width
                  and .10 * width <= line["bbox"][2] - line["bbox"][0] <= .65 * width
                  and not _DISPLAY_PROSE.search(line["text"])
                  and len(line["text"]) <= 80]
    groups = []
    for line in sorted(candidates, key=lambda item: item["bbox"][1]):
        previous = groups[-1][-1]["bbox"] if groups else None
        x0, y0, x1, y1 = line["bbox"]
        if (previous and y0 - previous[3] <= 10 and y1 - y0 <= 55
                and abs(x0 - previous[0]) <= .07 * width and abs(x1 - previous[2]) <= .07 * width):
            groups[-1].append(line)
        else:
            groups.append([line])
    return [group for group in groups if 2 <= len(group) <= 5
            and sum("=" in line["text"] for line in group) >= 2]


def _straighten_display(gray):
    """Choose the rotation whose ink best separates into printed rows."""
    height, width = gray.shape
    ink = cv2.adaptiveThreshold(gray, 1, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 11)
    def projection(angle):
        matrix = cv2.getRotationMatrix2D((width / 2, height / 2), angle, 1)
        aligned = cv2.warpAffine(ink, matrix, (width, height))
        return np.square(aligned.sum(axis=1)).sum(), matrix

    _, transform = max((projection(angle) for angle in range(-4, 5)), key=lambda candidate: candidate[0])
    straight = cv2.warpAffine(gray, transform, (width, height), borderValue=255)
    return straight, cv2.invertAffineTransform(transform)


def display_row_bands(gray):
    """Isolate rows with a visible, nearly empty strip between them."""
    ink = cv2.adaptiveThreshold(gray, 1, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 11)
    height, width = ink.shape
    dark = (ink.sum(axis=1) >= max(4, .022 * width)).astype(np.uint8)[:, None]
    dark = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, np.ones((max(3, round(.022 * height)) | 1, 1), np.uint8))[:, 0]
    edges = np.flatnonzero(np.diff(np.r_[False, dark > 0, False]))
    pieces = [(int(top), int(bottom)) for top, bottom in zip(edges[::2], edges[1::2], strict=True)
              if bottom - top >= .065 * height]
    if not 2 <= len(pieces) <= 5:
        return []
    margins = [max(0, pieces[0][0] - 6),
               *((a[1] + b[0]) // 2 for a, b in zip(pieces, pieces[1:])),
               min(height, pieces[-1][1] + 6)]
    return list(zip(margins, margins[1:]))


def display_equal_sign(gray):
    """Find two isolated horizontal strokes at the same x on a display row."""
    height, width = gray.shape
    ink = cv2.adaptiveThreshold(gray, 1, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 12)
    kernel = np.ones((1, max(5, round(.021 * width))), np.uint8)
    strokes = cv2.morphologyEx(ink, cv2.MORPH_OPEN, kernel)
    _, _, stats, _ = cv2.connectedComponentsWithStats(strokes)
    bars = sorted((int(x), int(y), int(x + w), int(y + h)) for x, y, w, h, _ in stats[1:]
                  if h <= .16 * height and w >= 3 * h and w <= .125 * width
                  and .24 * width <= x + w / 2 <= .76 * width)
    pairs = []
    for index, (a, b, c, d) in enumerate(bars):
        for x0, y0, x1, y1 in bars[index + 1:]:
            gap = max(b, y0) - min(d, y1)
            overlap = min(c, x1) - max(a, x0)
            if (max(1, .025 * height) <= gap <= .22 * height
                    and overlap >= .70 * max(c - a, x1 - x0)):
                pairs.append((min(a, x0), min(b, y0), max(c, x1), max(d, y1)))
    return pairs[0] if len(pairs) == 1 else None


@dataclass(frozen=True)
class BevelledFraction:
    numerator: np.ndarray
    denominator: np.ndarray
    left: int
    right: int


def matching_fraction_digits(first: np.ndarray, second: np.ndarray) -> bool:
    """Compare two local raster samples before reusing a neighboring reading."""
    shapes = []
    for image in (first, second):
        _, ink = cv2.threshold(image, 0, 1, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
        ys, xs = np.nonzero(ink)
        if not xs.size:
            return False
        tile = image[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
        height, width = tile.shape
        if min(tile.shape) < 5:
            return False
        shape = cv2.resize((255 - tile) / 255, (48, 32), interpolation=cv2.INTER_AREA)
        shapes.append((width / height, shape))
    (a, left), (b, right) = shapes
    return abs(a - b) <= .11 and float(np.mean(np.abs(left - right))) <= .115


def bevelled_fraction_crops(gray, contrast=9):
    """Use the printed diagonal slash to separate the tiny numerator and denominator."""
    height, width = gray.shape
    if min(height, width) < 12:
        return None
    ink = cv2.adaptiveThreshold(gray, 1, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 25, contrast)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(ink)
    candidates = []
    for label, (x, y, w, h, area) in enumerate(stats[1:], 1):
        if (not .25 * height <= h <= height or not .23 <= w / h <= 1.20
                or not .21 * width <= x + w / 2 <= .79 * width or not .11 <= area / (w * h) <= .65):
            continue
        iy, ix = np.nonzero(labels[y:y + h, x:x + w] == label)
        correlation = np.corrcoef(ix, iy)[0, 1]
        if correlation <= -.82:
            candidates.append((label, x, y, w, h))
    if len(candidates) != 1:
        return None
    label, x, y, w, h = candidates[0]
    left, right = [], []
    for k, (a, b, aw, bh, area) in enumerate(stats[1:], 1):
        if (k == label or not .14 * height <= bh <= .67 * height or
                not .16 <= aw / bh <= 1.65 or area < 4):
            continue
        if a + aw / 2 < x + .5 * w and b + bh <= y + .68 * h:
            left.append(k)
        if a + aw / 2 > x + .5 * w and b >= y + .27 * h:
            right.append(k)
    if not (1 <= len(left) <= 3 and 1 <= len(right) <= 3):
        return None
    images, crop_boxes = [], []
    for indices in (left, right):
        keep = np.isin(labels, indices)
        ys, xs = np.nonzero(keep)
        # Keep the grey levels inside the glyphs. Rendering the threshold
        # mask as text can close the open curl of a small serif digit.
        padding = max(1, round(.10 * (ys.max() - ys.min() + 1)))
        allowed = cv2.dilate(keep.astype(np.uint8), np.ones((2 * padding + 1, 2 * padding + 1), np.uint8)) > 0
        x0, y0 = max(0, xs.min() - padding), max(0, ys.min() - padding)
        x1, y1 = xs.max() + padding + 1, ys.max() + padding + 1
        images.append(np.where(allowed[y0:y1, x0:x1], gray[y0:y1, x0:x1], 255).astype(np.uint8))
        crop_boxes.append((int(xs.min()), int(xs.max()) + 1))
    return BevelledFraction(*images, min(x[0] for x in crop_boxes), max(x[1] for x in crop_boxes))


_LETTER_INDEX = re.compile(r"[A-ZАВСЕНКМОРТХУ]")
_SUBSCRIPT = str.maketrans("0123456789", "₀₁₂₃₄₅₆₇₈₉")
_POINT_LETTERS = str.maketrans("АВСЕНКМОРТХУ", "ABCEHKMOPTXY")


def _triangle_shape(gray):
    if min(gray.shape) < 7:
        return False
    _, ink = cv2.threshold(gray, 0, 1, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    y, x = np.nonzero(ink)
    if x.size == 0:
        return False
    glyph = ink[y.min():y.max() + 1, x.min():x.max() + 1]
    height, width = glyph.shape
    if height < 8 or not .70 <= width / height <= 1.5:
        return False
    # Unlike the letter A, the outlined triangle has a stroke along the
    # foot and an empty interior all the way down to that stroke.
    run = max(1, round(.20 * height))
    base = glyph[-run:].mean(axis=1).max()
    inside = glyph[round(.34 * height):round(.77 * height), round(.37 * width):round(.63 * width)]
    tip = glyph[:run, :].any(axis=0).mean()
    return base >= .79 and inside.size and inside.mean() <= .18 and tip <= .48


def reread_display_symbols(gray, line, read):
    """Recover printed triangle symbols and visibly lowered digits in display equations."""
    changes = {}
    for glyph in line.glyphs:
        x, y, right, bottom = glyph.box
        if glyph.text in {"A", "А", "Д", "Δ", "∆"} and _triangle_shape(gray[max(0, y):bottom, max(0, x):right]):
            changes[glyph.at] = "△"
    for letter, mark in zip(line.glyphs, line.glyphs[1:]):
        if (not _LETTER_INDEX.fullmatch(letter.text) or mark.at != letter.at + 1
                or mark.text not in "0123456789,.'’l"):
            continue
        a, b, c, d = letter.box
        x, y, right, bottom = mark.box
        height = d - b
        if (height < 9 or not -.20 * height <= x - c <= .33 * height
                or not .37 * height <= bottom - y <= .86 * height
                or y < b + .38 * height or bottom < d + .10 * height):
            continue
        pad = max(1, round(.06 * height))
        tile = gray[max(0, y - pad):bottom + pad, max(0, x - pad):right + pad]
        digit = read(tile)
        if len(digit) == 1 and digit.isdecimal():
            changes[mark.at] = digit.translate(_SUBSCRIPT)
    if not changes:
        return line
    words = []
    at = 0
    for word, box in line.words:
        words.append(("".join(changes.get(at + i, char) for i, char in enumerate(word)), box))
        at += len(word) + 1
    for i, (word, box) in enumerate(words):
        if word == "△" and i + 1 < len(words):
            label, label_box = words[i + 1]
            if re.fullmatch(r"[A-ZАВСЕНКМОРТХУ₀-₉]{2,9}[.,;]?", label):
                words[i + 1] = label.translate(_POINT_LETTERS), label_box
    return replace(line, text=" ".join(value for value, _ in words), words=words)


def _usable_display(text):
    sides = re.split(r"={1,2}", text)
    return (len(sides) == 2 and all(any(c.isalnum() for c in part) for part in sides)
            and not _DISPLAY_PROSE.search(text))


def _display_reading_score(text):
    return _equation_score(text) + 3 * len(re.findall(r"\d+\s*/\s*\d+", text))


def reread_display_groups(render, lines, cut, read, audit=None):
    """Give adjacent display equations one local segmentation pass."""
    replacements = {}
    discarded = set()
    sides = ((0, cut), (cut, 1000)) if cut else ((0, 1000),)
    groups = [group for left, right in sides for group in _display_groups(lines, left, right)]
    if not groups:
        return lines
    gray = render()
    height, width = gray.shape
    for group in groups:
        x0 = max(0, min(line["bbox"][0] for line in group) - 8)
        y0 = max(0, min(line["bbox"][1] for line in group) - 5)
        x1 = min(1000, max(line["bbox"][2] for line in group) + 8)
        y1 = min(1000, max(line["bbox"][3] for line in group) + 3)
        left, top, right, bottom = [round(n * d / 1000) for n, d in zip(
            (x0, y0, x1, y1), (width, height, width, height), strict=True)]
        if min(right - left, bottom - top) < 32:
            continue
        crop, inverse = _straighten_display(gray[top:bottom, left:right])
        candidate = read(crop)
        clean = [line for line in candidate if _usable_display(line.text)]
        original = [line["text"] for line in group if _usable_display(line["text"])]
        if audit is not None:
            audit.append({"region": [x0, y0, x1, y1], "lines": [line.text for line in candidate]})
        if len(clean) != len(candidate) or len(clean) < len(group):
            continue
        if (len(clean) == len(original)
                and sum(_display_reading_score(line.text) for line in clean)
                <= sum(map(_display_reading_score, original))):
            continue

        def page_box(box):
            a, b, c, d = box
            corners = np.array([inverse @ [x, y, 1] for x in (a, c) for y in (b, d)])
            lo, hi = corners.min(axis=0) + (left, top), corners.max(axis=0) + (left, top)
            return [round(1000 * n / size) for n, size in zip((*lo, *hi), (width, height) * 2, strict=True)]

        replacements[id(group[0])] = [
            {"text": line.text, "bbox": page_box(line.box), "isolated_display": True,
             "source_words": [{"text": word, "bbox": page_box(box)} for word, box in line.words]}
            for line in clean
        ]
        discarded.update(id(line) for line in group[1:])
    return [part for line in lines if id(line) not in discarded for part in replacements.get(id(line), [line])]


def _shape(ink: np.ndarray, box: Box) -> np.ndarray:
    h, w = ink.shape[:2]
    x0, y0, x1, y1 = max(0, int(box[0])), max(0, int(box[1])), min(w, int(box[2])), min(h, int(box[3]))
    if x1 <= x0 or y1 <= y0:
        raise ValueError("Empty glyph crop")
    return cv2.resize(ink[y0:y1, x0:x1], (14, 20), interpolation=cv2.INTER_AREA).astype(np.float32)


def _digits(ink: np.ndarray, lines: list[Line], height: float) -> dict[str, list[tuple[np.ndarray, float]]]:
    h, w = ink.shape[:2]
    digits: dict[str, list[tuple[np.ndarray, float]]] = {}
    for line in lines:
        for glyph in line.glyphs:
            x0, y0, x1, y1 = glyph.box
            if (glyph.text in "0123456789" and len(glyph.text) == 1 and glyph.confidence >= 96
                    and .8 * height <= y1 - y0 <= 1.25 * height
                    and 0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h):
                examples = digits.setdefault(glyph.text, [])
                if len(examples) < 16:
                    examples.append((_shape(ink, glyph.box), (x1 - x0) / (y1 - y0)))
    return digits


def _read_digit(ink: np.ndarray, box: Box, digits: dict, *, stacked: bool = False) -> str:
    x0, y0, x1, y1 = box
    shape = _shape(ink, box)
    aspect = (x1 - x0) / (y1 - y0)
    loops = None
    if stacked:
        background = 1 - np.pad(ink[y0:y1, x0:x1], 1)
        _, _, spaces, _ = cv2.connectedComponentsWithStats(background, connectivity=4)
        loops = sum(area >= 3 for _, _, _, _, area in spaces[2:])
    scores = sorted(
        (min(float(np.mean(np.abs(shape - template))) + .16 * abs(aspect - ratio)
             for template, ratio in examples), value)
        for value, examples in digits.items()
        if value != "8" or loops in (None, 2)
    )
    if len(scores) >= 2 and scores[0][0] <= .26 and scores[1][0] - scores[0][0] >= .022:
        return scores[0][1]
    return ""


def _small_digits(ink: np.ndarray, bar: Box, height: float, visible_above: bool) -> list[Box]:
    x0, y0, x1, y1 = bar
    pad = round(.15 * height)
    left_edge, right_edge = max(0, x0 - pad), min(ink.shape[1], x1 + pad)
    reach = round(1.65 * height)
    top_edge, bottom_edge = (max(0, y0 - reach), y0) if visible_above else (y1, min(ink.shape[0], y1 + reach))
    region = ink[top_edge:bottom_edge, left_edge:right_edge]
    if not region.size:
        return []
    region = cv2.morphologyEx(region, cv2.MORPH_CLOSE, np.ones((3, 1), np.uint8),
                              borderType=cv2.BORDER_CONSTANT, borderValue=0)
    _, _, stats, _ = cv2.connectedComponentsWithStats(region)
    selected = []
    for x, y, w, h, area in stats[1:]:
        if not (area >= 3 and .52 * height <= h <= 1.15 * height and .13 * height <= w <= .98 * height):
            continue
        left, top = left_edge + int(x), top_edge + int(y)
        right, bottom = left + int(w), top + int(h)
        overlap = min(right, x1) - max(left, x0)
        distance = y0 - bottom if visible_above else top - y1
        if overlap >= .65 * (right - left) and 0 <= distance <= .65 * height:
            selected.append((left, top, right, bottom))
    return sorted(selected)


def _centered_stack(top: list[Box], bottom: list[Box], bar: Box, baseline: float, height: float) -> bool:
    if not (1 <= len(top) <= 3 and 1 <= len(bottom) <= 3):
        return False
    if max(box[3] for box in top) > baseline - .28 * height or max(box[3] for box in bottom) < baseline + .13 * height:
        return False
    center = (bar[0] + bar[2]) / 2
    tolerance = max(.21 * height, .16 * (bar[2] - bar[0]))
    return all(abs((row[0][0] + row[-1][2]) / 2 - center) <= tolerance for row in (top, bottom))


def _fraction_edit(line: Line, bar: Box, top: list[Box], bottom: list[Box], text: str) -> tuple[int, int, str]:
    left = min(bar[0], top[0][0], bottom[0][0])
    right = max(bar[2], top[-1][2], bottom[-1][2])
    glyphs = [g for g in line.glyphs if left <= (g.box[0] + g.box[2]) / 2 <= right
              and min(b[1] for b in top) <= (g.box[1] + g.box[3]) / 2 <= max(b[3] for b in bottom)]
    if glyphs:
        start = glyphs[0].at
        end = glyphs[-1].at + len(glyphs[-1].text)
        if any(re.fullmatch(r"[а-яё]", g.text, re.I) and g.confidence >= 98 for g in glyphs):
            return start, end, line.text[start:end]
    else:
        start = end = next((g.at for g in line.glyphs if g.box[0] > right), len(line.text))
    prefix = " " if start and line.text[start - 1].isalnum() else ""
    suffix = " " if end < len(line.text) and line.text[end].isalnum() else ""
    return start, end, prefix + text + suffix


def _apply(text: str, edits: list[tuple[int, int, str]]) -> tuple[str, int]:
    end_before = len(text) + 1
    count = 0
    for start, end, value in sorted(set(edits), reverse=True):
        if end <= end_before and text[start:end] != value:
            text = text[:start] + value + text[end:]
            end_before = start
            count += 1
    return text, count


def _printed_wrap(line: Line, marks: list[Box], baseline: float, height: float):
    """Verify a misread end-of-line mark against the dash in the scan."""
    if not re.search(r"[а-яё]{2,}[.:]$", line.text, re.I) or not line.glyphs:
        return None
    last = line.glyphs[-1]
    if last.text not in ".:":
        return None
    x0, y0, x1, y1 = last.box
    for a, b, c, d in marks:
        if (max(a, x0 - .18 * height) < min(c, x1 + .18 * height)
                and .15 * height <= c - a <= .65 * height and c - a >= 1.2 * (d - b)
                and baseline - .76 * height <= b <= baseline - .23 * height):
            return last.at, last.at + 1, "-"
    return None


def _unit_powers(line: Line, components: list[Box], binary, digits, baseline: float, height: float):
    for unit in _UNIT.finditer(line.text):
        last = next((g for g in line.glyphs if g.at == unit.end(1) - 1), None)
        if last is None:
            continue
        right = last.box[2]
        nearby = [box for box in components if right - .35 * height <= box[0] <= right + .42 * height
                  and baseline - 1.39 * height <= box[1] and box[3] <= baseline - .19 * height]
        if len(nearby) != 1 or (digit := _read_digit(binary, nearby[0], digits)) not in ("2", "3"):
            continue
        suffix = next((g for g in line.glyphs if g.at == unit.end(1)), None)
        box = nearby[0]
        consume_suffix = (unit[2] and suffix and max(box[0], suffix.box[0]) < min(box[2], suffix.box[2])
                          and max(box[1], suffix.box[1]) < min(box[3], suffix.box[3]))
        name = unit[1].lower().translate(str.maketrans("cxkmх", "сккмк"))
        yield unit.start(1), unit.end(2) if consume_suffix else unit.end(1), name + digit.translate(_SUPER)


def _numeric_marks(line: Line, marks: list[Box], baseline: float, height: float):
    choices = len(re.findall(r"(?:^|\s)[а-яa-z06]\)\s*[-−—]?\d", line.text, re.I))
    if choices < 2:
        return
    digits = [glyph for glyph in line.glyphs if glyph.text.isdecimal() and len(glyph.text) == 1]
    for left, right in zip(digits, digits[1:]):
        between = line.text[left.at + 1:right.at]
        if right.box[0] < left.box[2] or between not in {"", ".", "-", "−", "—"}:
            continue
        gap = right.box[0] - left.box[2]
        if gap > .65 * height:
            continue
        visible = [(a, b, c, d) for a, b, c, d in marks
                   if left.box[2] - .06 * height <= a and c <= right.box[0] + .06 * height
                   and .08 * height <= c - a <= .28 * height]
        if any(baseline - .72 * height <= b <= baseline - .28 * height for _, b, _, _ in visible):
            yield left.at + 1, right.at, "·"
        if not between and left.text == "0" and re.match(r"\d{2,}(?!\d)", line.text[right.at:]):
            if (left.at == 0 or not line.text[left.at - 1].isdigit()) and any(
                baseline - .21 * height <= b <= baseline + .12 * height and d >= baseline - .08 * height
                for _, b, _, d in visible
            ):
                yield left.at + 1, right.at, ","


def math_repairs(gray: np.ndarray, lines: list[Line]) -> dict[Box, tuple[str, int, int]]:
    """Use observed glyph positions and digit shapes on the same page."""
    heights = [g.box[3] - g.box[1] for line in lines for g in line.glyphs
               if len(g.text) == 1 and g.text.isdecimal() and g.confidence >= 96]
    if len(heights) < 12 or median(heights) < 8:
        return {}
    height = median(heights)
    binary = cv2.adaptiveThreshold(gray, 1, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 13)
    horizontal = cv2.morphologyEx(binary, cv2.MORPH_OPEN, np.ones((1, max(3, round(.45 * height) | 1)), np.uint8))
    _, _, rules, _ = cv2.connectedComponentsWithStats(horizontal)
    bars = [(int(x), int(y), int(x + w), int(y + h)) for x, y, w, h, _ in rules[1:]
            if h <= .26 * height and w <= 2.8 * height and w >= 2.7 * h]
    _, _, stats, _ = cv2.connectedComponentsWithStats(binary)
    small = [(int(x), int(y), int(x + w), int(y + h)) for x, y, w, h, area in stats[1:]
             if area >= 3 and .22 * height <= h <= .9 * height and .13 * height <= w <= .92 * height]
    punctuation = [(int(x), int(y), int(x + w), int(y + h)) for x, y, w, h, area in stats[1:]
                   if area >= 2 and .08 * height <= w <= .65 * height and h <= .36 * height]
    digits = _digits(binary, lines, height)
    result = {}
    for line in lines:
        formula = math_line(line.text) or bool(re.search(r"[a-zаху]\s*=\s*[a-zаху]", line.text, re.I))
        baseline = [g.box[3] for g in line.glyphs if g.text.isalnum() and g.box[3] - g.box[1] >= .75 * height]
        if not baseline:
            continue
        y = median(baseline)
        components = [box for box in small if line.box[0] <= box[0] <= line.box[2]
                      and y - 2.1 * height <= box[1] <= y + .55 * height]
        fractions = []
        stacks = []
        for bar in bars if formula or any(char.isdecimal() for char in line.text) else ():
            if not (line.box[0] <= bar[0] <= line.box[2] and y - .9 * height <= bar[1] <= y - .05 * height):
                continue
            # Crop separately so a pixel connecting a digit and the bar
            # does not hide the digit within a single connected component.
            top = _small_digits(binary, bar, height, True)
            bottom = _small_digits(binary, bar, height, False)
            if not _centered_stack(top, bottom, bar, y, height):
                continue
            above = [_read_digit(binary, box, digits, stacked=True) for box in top]
            below = [_read_digit(binary, box, digits, stacked=True) for box in bottom]
            if all(above) and all(below):
                fractions.append(_fraction_edit(line, bar, top, bottom, "".join(above) + "/" + "".join(below)))
                stacks.extend(top + bottom)
        powers = list(_unit_powers(line, components, binary, digits, y, height))
        for base, following in zip(line.glyphs, line.glyphs[1:]) if formula else ():
            if (base.text not in _POWER_BASES or following.text not in _AMBIGUOUS_EXPONENT
                    or following.at > base.at + 2 or base.box[3] - base.box[1] < .62 * height):
                continue
            x0, y0, x1, y1 = following.box
            if y1 > y - .3 * height or x0 - base.box[2] > .48 * height:
                continue
            nearby = [box for box in components if box not in stacks
                      and x0 - 1 <= box[0] <= x1 and y0 - 1 <= box[1] <= y1
                      and box[3] <= y - .3 * height]
            if len(nearby) == 1 and (digit := _read_digit(binary, nearby[0], digits)):
                powers.append((base.at + 1, following.at + 1, digit.translate(_SUPER)))
        _, fraction_count = _apply(line.text, fractions)
        _, power_count = _apply(line.text, powers)
        marks = [box for box in punctuation if line.box[0] <= box[0] <= line.box[2]
                 and y - height <= box[1] <= y + .17 * height]
        adjacent = min((following for following in lines
                        if .58 * height <= following.box[1] - line.box[1] <= 2.4 * height
                        and abs(following.box[0] - line.box[0]) <= 3 * height),
                       key=lambda following: following.box[1], default=None)
        wrap = _printed_wrap(line, marks, y, height) if adjacent and re.match(r"[а-яё]{2}", adjacent.text) else None
        marks_edits = list(_numeric_marks(line, marks, y, height))
        text, _ = _apply(line.text, fractions + powers + marks_edits + ([wrap] if wrap else []))
        if line.text != text:
            result[line.box] = (text, fraction_count, power_count)
    return result
