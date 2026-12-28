"""Verify small punctuation and raised digits in the original word rasters."""

from __future__ import annotations

import re
from collections import defaultdict
from statistics import median

import cv2
import numpy as np

from src.corpus.math_ocr import _read_digit, _shape

_WRAP = re.compile(r"[а-яё]{2,}[.:]$", re.I)
_LOWER = re.compile(r"^[а-яё]{2}")
_DECIMAL = re.compile(r"[−—-]?0(\d{2,4})([.;])?$")
_DUPLICATE_DECIMAL = re.compile(r"(\d{1,3})/\1,(\d+)$")
_DECIMAL_PI = re.compile(r"\d+[,.]\d+n[;,.]?$")
_ASSIGNMENT = re.compile(r"[A-Za-zα-ω][*′']?=$", re.I)
_INDEXED_SYMBOL = re.compile(r"([a-zа-яα-ω])([0-9])(\*)?(?==|$)", re.I)
_STAR_SYMBOL = re.compile(r"[a-zа-яα-ω]\*(?==|$)", re.I)
_VALUE = re.compile(r"=\s*[−+-]?\s*[0-9]")
_ADDITION = re.compile(r"=[−+-]?\d+(?:[,.]\d+)?\+$")
_DAMAGED_OPERAND = re.compile(r"([a-zа-яα-ω])[^\w\s=+−]{1,2}", re.I)
_SHORT_SYMBOL = re.compile(r"[\w№]{1,3}[*′'}.,]?", re.I)
_SUBSCRIPTS = str.maketrans("0123456789", "₀₁₂₃₄₅₆₇₈₉")
_SAMPLE_NUMBER = re.compile(r"([1-9]\d{0,3})[;.]?$")
_UNIT = re.compile(r"(г/)?([скcхxk][мm])([‘’'°.,]?)([).;]*)$", re.I)
_UNIT_CYRILLIC = str.maketrans("cxkmх", "сккмк")


def _crop_bounds(shape, box, padding):
    height, width = shape
    x0, y0, x1, y1 = [round(value * scale / 1000)
                      for value, scale in zip(box, (width, height) * 2, strict=True)]
    pad = max(2, round((y1 - y0) * padding))
    return max(0, x0 - pad), max(0, y0 - pad), min(width, x1 + pad), min(height, y1 + pad)


def _ink_at(gray, box, *, padding=.12, uniform_background=False):
    x0, y0, x1, y1 = _crop_bounds(gray.shape, box, padding)
    crop = gray[y0:y1, x0:x1]
    if min(crop.shape) < 8:
        return None, []
    if crop.shape[0] < 28:
        crop = cv2.resize(crop, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    if uniform_background:
        _, ink = cv2.threshold(crop, 0, 1, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    else:
        ink = cv2.adaptiveThreshold(crop, 1, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 27, 12)
    _, _, stats, _ = cv2.connectedComponentsWithStats(ink)
    boxes = [(int(x), int(y), int(x + w), int(y + h)) for x, y, w, h, area in stats[1:]
             if area >= 4 and x > 0 and y > 0 and x + w < ink.shape[1] and y + h < ink.shape[0]]
    return ink, sorted(boxes)


def _height(box):
    return box[3] - box[1]


def _components(boxes):
    if len(boxes) < 2:
        return [], 0
    reference = median(_height(box) for box in sorted(boxes, key=_height)[-(len(boxes) + 1) // 2:])
    return [box for box in boxes if _height(box) >= .64 * reference], reference


def _digits(gray, lines):
    digits = defaultdict(list)
    for line in lines:
        for word in line.get("source_words", []):
            if not (match := _SAMPLE_NUMBER.fullmatch(word["text"])):
                continue
            ink, boxes = _ink_at(gray, word["bbox"])
            body, reference = _components(boxes)
            if len(body) != len(match[1]) or reference < 7 or max(_height(box) for box in body) > 1.35 * min(map(_height, body)):
                continue
            for digit, box in zip(match[1], body, strict=True):
                if len(digits[digit]) < 12:
                    digits[digit].append((_shape(ink, box), (box[2] - box[0]) / _height(box)))
    return digits


def _dash(boxes):
    if len(boxes) < 3:
        return False
    before, dash = boxes[-2:]
    reference = _height(before)
    width = dash[2] - dash[0]
    return (reference >= 6 and .15 * reference <= width <= .72 * reference
            and _height(dash) <= .38 * reference and dash[0] >= before[2] - 1
            and before[1] + .23 * reference <= (dash[1] + dash[3]) / 2 <= before[3] - .18 * reference)


def _printed_period(boxes):
    if len(boxes) < 3:
        return False
    letter, mark = boxes[-2:]
    size = _height(letter)
    height = _height(mark)
    width = mark[2] - mark[0]
    return (size >= 6 and .12 * size <= height <= .48 * size and .65 * height <= width <= 1.5 * height
            and letter[2] <= mark[0] <= letter[2] + .60 * size
            and letter[3] - .22 * size <= mark[3] <= letter[3] + .24 * size)


def _decimal(boxes, count, comma_after=1):
    body, reference = _components(boxes)
    if len(body) != count or reference < 6:
        return False
    zero, following = body[comma_after - 1:comma_after + 1]
    return any(zero[2] - 1 <= box[0] < box[2] <= following[0] + 1
               and .18 * reference <= _height(box) < .60 * reference
               and .10 * reference <= box[2] - box[0] <= .45 * reference
               and zero[3] - .13 * reference <= box[3] <= zero[3] + .40 * reference
               for box in boxes)


def _pi_shape(ink) -> bool:
    height, width = ink.shape
    if height < 9 or not .65 * height <= width <= 1.55 * height:
        return False
    # A crossbar reaches both edges near the top. Below it the two strokes
    # leave the middle open; a Latin n has a shoulder, not this crossbar.
    top = ink[:round(.45 * height)]
    bar = (top.mean(axis=1) >= .77) & top[:, :max(1, width // 5)].any(axis=1) \
        & top[:, -max(1, width // 5):].any(axis=1)
    lower = ink[round(.44 * height):round(.84 * height)]
    middle = lower[:, round(.43 * width):round(.57 * width)]
    stems = lower[:, :width // 3].any(axis=1) & lower[:, -max(1, width // 3):].any(axis=1)
    return bool(middle.size and np.any(bar[:-1] & bar[1:]) and stems.mean() >= .75 and middle.mean() <= .18)


def _assignment_ink(gray, word, combined):
    ink, boxes = _ink_at(gray, word["bbox"], padding=.20, uniform_background=True)
    if not boxes:
        return ink, []
    # Isolate glyphs substantial relative to the base before classifying
    # their positions. Scanner specks otherwise look like extra indices.
    size = max(map(_height, boxes))
    boxes = [box for box in boxes if _height(box) >= .12 * size or box[2] - box[0] >= .45 * size]
    if not combined:
        return ink, boxes
    # The two aligned horizontal strokes delimit the symbol, even when OCR
    # emits the whole assignment as a single word.
    for bar in boxes:
        x0, y0, x1, y1 = bar
        width = x1 - x0
        if width < 4 * _height(bar):
            continue
        for other in boxes:
            a, b, c, _ = other
            if (abs(a - x0) <= .15 * width and abs(c - x1) <= .15 * width
                    and c - a >= 4 * _height(other) and y1 <= b <= y0 + .40 * width):
                return ink, [box for box in boxes if box[2] <= x0]
    return ink, []


def _scripts(boxes):
    if len(boxes) not in (2, 3):
        return None, None
    base, *marks = boxes
    height = _height(base)
    if height < 12 or any(not base[2] - .12 * height <= box[0] <= base[2] + .65 * height
                          for box in marks):
        return None, None
    lower = [box for box in marks if box[1] >= base[1] + .18 * height and box[3] >= base[3] + .08 * height
             and .45 * height <= _height(box) <= 1.15 * height]
    upper = [box for box in marks if box[1] <= base[1] - .25 * height and box[3] <= base[1] + .43 * height
             and .25 * height <= _height(box) <= .85 * height]
    if len(lower) + len(upper) != len(marks) or len(lower) > 1 or len(upper) > 1:
        return None, None
    return next(iter(lower), None), next(iter(upper), None)


def _star_shape(ink, box):
    aspect = (box[2] - box[0]) / _height(box)
    if not .68 <= aspect <= 1.38:
        return None
    shape = _shape(ink, box)
    corners = (shape[:4, :4], shape[:4, -4:], shape[-4:, :4], shape[-4:, -4:])
    if sum(corner.mean() for corner in corners) / 4 > .40 or shape[6:14, 4:10].mean() < .65:
        return None
    return shape


def _restore_index(word, base, digit, suffix=""):
    original = word["text"]
    word["text"] = base + digit.translate(_SUBSCRIPTS) + "*" + suffix
    word["ocr_index"] = {"original_text": original, "subscript": digit, "superscript": "*"}


def _restore_repeated_indices(gray, lines, templates):
    changed = 0
    for line in lines:
        words = line.get("source_words", [])
        for prev, word in zip(words, words[1:]):
            match = _DAMAGED_OPERAND.fullmatch(word["text"])
            if match is None or match[1] not in templates or not _ADDITION.fullmatch(prev["text"]):
                continue
            ink, boxes = _assignment_ink(gray, word, combined=False)
            index, star = _scripts(boxes)
            if index is None or star is None:
                continue
            glyphs = [_shape(ink, box) for box in (boxes[0], index, star)]
            labels = {digit for digit, reference in templates[match[1]]
                      if all(np.mean(np.abs(a - b)) <= limit
                             for a, b, limit in zip(glyphs, reference, (.24, .20, .24), strict=True))}
            if len(labels) == 1:
                _restore_index(word, match[1], labels.pop())
                line["text"] = " ".join(w["text"] for w in words)
                changed += 1
    return changed


def restore_scan_indices(gray: np.ndarray, lines: list[dict], *, render_detail=None) -> int:
    """Recover a lowered digit and a raised star only when the raster supports both."""
    candidates, references = [], []
    for line in lines:
        words = line.get("source_words", [])
        for i, word in enumerate(words):
            text = word["text"]
            match = _INDEXED_SYMBOL.match(text) or _STAR_SYMBOL.match(text)
            if match is None:
                continue
            combined = match.end() < len(text)
            after = text[match.end():] if combined else " ".join(w["text"] for w in words[i + 1:i + 3])
            if _VALUE.match(after):
                (candidates if match.re is _INDEXED_SYMBOL else references).append((line, word, match, combined))
    if not candidates or not references:
        return 0
    if render_detail is not None:
        gray = render_detail()
    stars = []
    for _, word, _, combined in references:
        ink, boxes = _assignment_ink(gray, word, combined)
        index, star = _scripts(boxes)
        if index is None and star is not None and (shape := _star_shape(ink, star)) is not None:
            stars.append(shape)
    if not stars:
        return 0
    templates = defaultdict(list)
    changed = 0
    for line, word, match, combined in candidates:
        ink, boxes = _assignment_ink(gray, word, combined)
        index, star = _scripts(boxes)
        if index is None or star is None or abs(index[0] - star[0]) > .3 * _height(boxes[0]):
            continue
        shape = _star_shape(ink, star)
        if shape is None or not any(np.mean(np.abs(shape - template)) <= .34 for template in stars):
            continue
        templates[match[1]].append((match[2], [_shape(ink, boxes[0]), _shape(ink, index), shape]))
        _restore_index(word, match[1], match[2], word["text"][match.end():])
        line["text"] = " ".join(w["text"] for w in line["source_words"])
        changed += 1
    return changed + (_restore_repeated_indices(gray, lines, templates) if templates else 0)


def locate_unread_indices(gray: np.ndarray, lines: list[dict], read_digit, *, render_detail=None) -> int:
    """Expose script glyphs that can be located but cannot be transcribed safely."""
    anchors = star_candidates = other_candidates = 0
    for line in lines:
        words = line.get("source_words", [])
        for offset, word in enumerate(words):
            symbol, equals, value = word["text"].partition("=")
            after = equals + value if equals else " ".join(w["text"] for w in words[offset + 1:offset + 3])
            if not _VALUE.match(after):
                continue
            if word.get("ocr_index") or _STAR_SYMBOL.fullmatch(symbol):
                anchors += 1
                if not word.get("ocr_index") and _SHORT_SYMBOL.fullmatch(symbol):
                    star_candidates += 1
            elif _SHORT_SYMBOL.fullmatch(symbol):
                other_candidates += 1
    if not anchors or not (other_candidates or (anchors >= 2 and star_candidates)):
        return 0
    if render_detail is not None:
        gray = render_detail()

    assignments, stars = [], []
    bases, digits = defaultdict(list), defaultdict(list)
    for line in lines:
        words = line.get("source_words", [])
        for offset, word in enumerate(words):
            symbol, equals, value = word["text"].partition("=")
            after = equals + value if equals else " ".join(w["text"] for w in words[offset + 1:offset + 3])
            if not _VALUE.match(after):
                continue
            if word.get("ocr_index") or _STAR_SYMBOL.fullmatch(symbol):
                ink, boxes = _assignment_ink(gray, word, bool(equals))
                index, star = _scripts(boxes)
                if star is not None and (shape := _star_shape(ink, star)) is not None:
                    stars.append(shape)
                    if word.get("ocr_index"):
                        bases[symbol[0]].append(_shape(ink, boxes[0]))
                        digit = word["ocr_index"]["subscript"]
                        if index is not None:
                            digits[digit].append(_shape(ink, index))
                elif not word.get("ocr_index") and _SHORT_SYMBOL.fullmatch(symbol) and 3 <= len(boxes) <= 6:
                    assignments.append((word, ink, boxes))
            elif _SHORT_SYMBOL.fullmatch(symbol):
                ink, boxes = _assignment_ink(gray, word, bool(equals))
                if 3 <= len(boxes) <= 6:
                    assignments.append((word, ink, boxes))
    if not stars:
        return 0

    unread = 0
    for word, ink, boxes in assignments:
        base, *scripts = boxes
        size = _height(base)
        if size < 12:
            continue
        raised = [box for box in scripts if _scripts([base, box])[1] is not None]
        starred = [box for box in raised if (shape := _star_shape(ink, box)) is not None
                   and any(np.mean(np.abs(shape - sample)) <= .34 for sample in stars)]
        if len(starred) != 1:
            continue
        star = starred[0]
        # A second script letter can sit farther right than the first. Keep
        # every component in order, including marks between the two levels.
        # A letter with a descender can end at the same height as its index.
        subscript = [box for box in scripts if box != star and box[0] >= base[2] - .12 * size
                     and box[1] >= base[1] + .18 * size and box[3] >= base[3] - .06 * size
                     and .38 * size <= _height(box) <= 1.25 * size]
        if not subscript:
            continue
        # A smaller following digit need not reach the baseline of a
        # descender on the main letter. Adjacent index glyphs share a band.
        indices = [subscript[0]]
        for box in scripts:
            left = indices[-1]
            if (box != star and box[0] > left[0] and -.12 * size <= box[0] - left[2] <= .25 * size
                    and abs(box[1] - left[1]) <= .22 * size and abs(box[3] - left[3]) <= .22 * size
                    and .34 * size <= _height(box) <= 1.25 * size):
                indices.append(box)
        shape = _shape(ink, base)
        matching_bases = [ch for ch, samples in bases.items()
                          if any(np.mean(np.abs(shape - sample)) <= .23 for sample in samples)]
        x0, y0, x1, y1 = _crop_bounds(gray.shape, word["bbox"], .20)
        scale = ((x1 - x0) / ink.shape[1], (y1 - y0) / ink.shape[0]) * 2
        parts = []
        for box in boxes:
            a, b, c, d = box
            part = {"level": ("base" if box == base else "superscript" if box == star else
                              "subscript" if box in indices else "unassigned"),
                    "bbox": [round(1000 * (origin + value * factor) / extent)
                             for origin, value, factor, extent in zip(
                                 (x0, y0) * 2, box, scale, gray.shape[::-1] * 2, strict=True)]}
            if box == star:
                part["reading"] = "*"
            elif box == base and len(matching_bases) == 1:
                part["candidate"] = matching_bases[0]
            elif box in indices:
                shape = _shape(ink, box)
                matching_digits = [digit for digit, samples in digits.items()
                                   if any(np.mean(np.abs(shape - sample)) <= .18 for sample in samples)]
                digit = ""
                if (box == indices[0] and word["text"][0].isdigit()
                        and abs(box[0] - star[0]) <= .30 * size):
                    digit = read_digit(ink[b:d, a:c])
                if len(digit) == 1 and digit in "0123456789":
                    part["candidate"] = digit
                elif len(matching_digits) == 1:
                    part["candidate"] = matching_digits[0]
            parts.append(part)
        word["ocr_unread_index"] = {"original_text": word["text"], "glyphs": parts}
        unread += 1
    return unread


def restore_scan_symbols(gray: np.ndarray, lines: list[dict], *, render_detail=None) -> int:
    """Check decimal OCR duplication and a misread π against their actual ink."""
    changes = 0
    detail = None
    for line in lines:
        words = line.get("source_words") or []
        changed = False
        for index, word in enumerate(words):
            text = word["text"]
            if match := _DUPLICATE_DECIMAL.fullmatch(text):
                whole, fraction = match.groups()
                _, boxes = _ink_at(gray, word["bbox"])
                digits = len(whole) + len(fraction)
                if len(boxes) != digits + 1 or not _decimal(boxes, digits, len(whole)):
                    if render_detail is None:
                        continue
                    if detail is None:
                        detail = render_detail()
                    _, boxes = _ink_at(detail, word["bbox"])
                    if len(boxes) != digits + 1 or not _decimal(boxes, digits, len(whole)):
                        continue
                word["text"] = f"{whole},{fraction}"
            elif match := _DECIMAL_PI.search(text):
                left = "".join(previous["text"] for previous in words[max(0, index - 3):index]) + text[:match.start()]
                if not _ASSIGNMENT.search(left):
                    continue
                ink, boxes = _ink_at(gray, word["bbox"])
                body, _ = _components(boxes)
                if not body:
                    continue
                x0, y0, x1, y1 = body[-1]
                if not _pi_shape(ink[y0:y1, x0:x1]):
                    continue
                word["text"] = text[:match.start()] + match[0].replace("n", "π")
            else:
                continue
            changes += 1
            changed = True
        if changed:
            line["text"] = " ".join(word["text"] for word in words)
    return changes


def _unit_power(ink, boxes, digits, read_digit):
    if len(boxes) < 3:
        return None
    body, _ = _components(boxes)
    if len(body) < 2:
        return None
    normal = body[:2]
    baseline = median(box[3] for box in normal)
    reference = median(_height(box) for box in normal)
    if abs(normal[0][3] - normal[1][3]) > .22 * reference:
        return None
    end = normal[-1][2]
    raised = [box for box in boxes if box not in normal and end - .15 * reference <= box[0] <= end + 1.25 * reference
              and .40 * reference <= _height(box) <= 1.22 * reference
              and baseline - 1.65 * reference <= box[1] and box[3] <= baseline - .25 * reference]
    if len(raised) != 1:
        return None
    digit = _read_digit(ink, raised[0], digits)
    if digit not in {"2", "3"} and read_digit:
        a, b, c, d = raised[0]
        digit = read_digit(ink[b:d, a:c])
    if digit not in {"2", "3"}:
        return None
    trailing = [box for box in boxes if box[0] >= raised[0][2] and _height(box) <= .55 * reference
                and box[3] >= baseline - .20 * reference]
    mark = "" if not trailing else "," if trailing[-1][3] > baseline + .16 * reference else "."
    return "²" if digit == "2" else "³", mark


def restore_printed_math(gray: np.ndarray, lines: list[dict], *, read_digit=None) -> int:
    """Restore only signs supported by the pixels of the accepted OCR words."""
    ordered = sorted((line for line in lines if line.get("source_words")), key=lambda line: line["bbox"][1])
    templates = _digits(gray, ordered)
    corrected = 0
    for row, line in enumerate(ordered):
        words = line["source_words"]
        changes = 0
        last = words[-1]
        if _WRAP.fullmatch(last["text"]) and row + 1 < len(ordered):
            following = ordered[row + 1]
            a, b, c, d = line["bbox"]
            x, y, right, _ = following["bbox"]
            # The next line restarts at the column's left margin. A small
            # buried period can only be corrected with a visible raised dash.
            if (_LOWER.match(following["text"]) and abs(a - x) <= 30 and x + 30 <= c
                    and .60 * (d - b) <= y - b <= 2.4 * (d - b) and right > a):
                _, boxes = _ink_at(gray, last["bbox"])
                if _dash(boxes):
                    last["text"] = last["text"][:-1] + "-"
                    changes += 1
        if re.fullmatch(r"[а-яё]{3,},", last["text"], re.I) and row + 1 < len(ordered):
            following = ordered[row + 1]
            _, top, _, bottom = line["bbox"]
            if following["bbox"][1] - bottom >= bottom - top and following["text"][:1].isupper():
                _, boxes = _ink_at(gray, last["bbox"], padding=.36)
                if _printed_period(boxes):
                    last["text"] = last["text"][:-1] + "."
                    changes += 1
        for index, word in enumerate(words):
            text = word["text"]
            if match := _DECIMAL.fullmatch(text):
                _, boxes = _ink_at(gray, word["bbox"])
                if _decimal(boxes, 1 + len(match[1])):
                    word["text"] = text[:match.start(1)] + "," + text[match.start(1):]
                    changes += 1
            elif (match := _UNIT.fullmatch(text)) and index and (len(templates) >= 3 or read_digit):
                before = words[index - 1]["text"]
                if not (re.fullmatch(r"\d+(?:,\d+)?", before) or before == "млн."):
                    continue
                ink, boxes = _ink_at(gray, word["bbox"])
                if not (power := _unit_power(ink, boxes, templates, read_digit)):
                    continue
                suffix = match[4] or (power[1] if match[3] in {",", "."} else "")
                word["text"] = (match[1] or "") + match[2].translate(_UNIT_CYRILLIC) + power[0] + suffix
                changes += 1
        if changes:
            line["text"] = " ".join(word["text"] for word in words)
            corrected += changes
    return corrected
