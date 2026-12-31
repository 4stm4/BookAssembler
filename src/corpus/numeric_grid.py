"""Recover compact printed tables whose rows share regularly spaced numeric columns."""

from dataclasses import dataclass
import re
from statistics import median

import cv2
import numpy as np

from src.analyzers.table.boxes import BoxCell, BoxGrid, _table_from_box_grid
from src.corpus.local_ocr import read_crop, read_fraction_digits
from src.corpus.math_ocr import _read_digit, _shape, bevelled_fraction_crops
from src.corpus.numeric_vision import reread_numeric_cells
from src.corpus.table_labels import (positioned_wrapped_label, read_leader_label,
                                     read_short_leader_label, read_sloped_row_labels)
from src.krm.identity import derive_composite_id
from src.krm.models import ContainerUnit, NormalizedRect, UnknownBlock
from src.krm.traversal import walk


@dataclass(frozen=True)
class NumericGrid:
    columns: list[int]
    edges: list[int]
    horizontal: np.ndarray


def _runs(mask):
    ends = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return list(zip(ends[::2], ends[1::2], strict=True))


def _rule_rows(horizontal, left, right, start, stop, minimum=.48):
    start = max(0, start)
    values = horizontal[start:stop, left:right].mean(axis=1)
    return [start + int(a + values[a:b].argmax()) for a, b in _runs(values >= minimum)]


def _grids(gray):
    height, width = gray.shape
    ink = (gray < 178).astype(np.uint8)
    vertical = cv2.morphologyEx(cv2.dilate(ink, np.ones((1, 5), np.uint8)), cv2.MORPH_OPEN,
                                np.ones((max(9, round(.032 * height)), 1), np.uint8))
    horizontal = cv2.morphologyEx(cv2.dilate(ink, np.ones((5, 1), np.uint8)), cv2.MORPH_OPEN,
                                  np.ones((1, max(18, round(.064 * width))), np.uint8))
    support = cv2.dilate(horizontal, np.ones((max(5, round(.018 * height)) | 1, 1), np.uint8))
    dense = np.array([sum(2 <= b - a < .032 * width for a, b in _runs(row)) >= 5 for row in vertical])
    dense = cv2.morphologyEx(dense.astype(np.uint8)[:, None], cv2.MORPH_CLOSE,
                            np.ones((max(3, round(.019 * height)) | 1, 1), np.uint8))[:, 0]
    for top, bottom in _runs(dense):
        if not .03 * height <= bottom - top <= .19 * height:
            continue
        rails = [int((a + b) // 2) for a, b in _runs(vertical[top:bottom].mean(axis=0) >= .15)
                 if .018 * width <= (a + b) / 2 <= .99 * width and b - a < .036 * width]
        if len(rails) < 6:
            continue
        gaps = np.diff(rails)
        possible_steps = [gap for gap in gaps if .036 * width <= gap <= .13 * width]
        if not possible_steps:
            continue
        typical = max(possible_steps, key=lambda size: sum(abs(g - size) <= .16 * size for g in possible_steps))
        step = median(g for g in possible_steps if abs(g - typical) <= .16 * typical)
        # One wider label column is common. Use only the regularly spaced
        # runs to establish the numeric part of the table.
        regular = []
        for i, gap in enumerate(gaps):
            count = round(gap / step)
            if 1 <= count <= 3 and abs(gap - count * step) <= .18 * step:
                regular.append((i, count))
        solid = [i for i, count in regular if count == 1]
        if len(solid) < 3 or len(regular) < .62 * len(gaps):
            continue
        first, last = rails[solid[0]], rails[regular[-1][0] + 1]
        top_rows = _rule_rows(support, first, last, top - round(.075 * height), top + 8)
        bottom_rows = _rule_rows(support, first, last, bottom - 8, bottom + round(.05 * height))
        if not top_rows or not bottom_rows:
            continue
        start, stop = top_rows[-1], bottom_rows[0]
        if not .045 * height <= stop - start <= .19 * height:
            continue
        radius = max(5, round(.025 * height))
        edge_ink = np.maximum(horizontal[max(0, start - radius):start + radius].max(axis=0),
                              horizontal[max(0, stop - radius):stop + radius].max(axis=0))
        edges = np.flatnonzero(edge_ink)
        if not edges.size:
            continue
        left, right = int(edges[0]), int(edges[-1])
        if not left < first < last <= right + 3:
            continue
        columns = [x for x in rails if left + .28 * step < x < right - .28 * step]
        # Missing ink may hide individual rails between measured ones.
        for i, count in regular:
            a, b = rails[i:i + 2]
            if first <= a < b <= last:
                columns.extend(round(a + j * (b - a) / count) for j in range(1, count))
        columns = [left, *sorted(columns), right]
        middle_start = start + round(.23 * (stop - start))
        middle_stop = start + round(.73 * (stop - start))
        divider = _rule_rows(support, first, last, middle_start, middle_stop)
        if not divider:
            divider = _rule_rows(support, first, last, middle_start, middle_stop, minimum=.26)
        if not divider and middle_start <= top < middle_stop:
            # Faint prints may retain the body rails but lose the horizontal
            # stroke. The shared start of the rails separates the bands.
            divider = [top]
        if len(divider) != 1:
            continue
        yield NumericGrid(columns, [start, divider[0], stop], horizontal)


def _short_header_tops(grid):
    top, divider, bottom = grid.edges
    body = bottom - divider
    if divider - top >= .48 * body:
        return None
    # The dense band can start on the divider when only a few vertical
    # rules survive in the header. Trace the outer rule across the narrow
    # columns before using that band's height to crop printed identifiers.
    low, high = max(0, divider - round(.95 * body)), divider - round(.31 * body)
    samples = []
    for left, right in zip(grid.columns[1:], grid.columns[2:]):
        pad = max(2, round(.12 * (right - left)))
        scores = grid.horizontal[low:high, left + pad:right - pad].mean(axis=1)
        if hits := _rule_rows(grid.horizontal, left + pad, right - pad, low, high, minimum=.68):
            samples.append(((left + right) / 2, max(hits, key=lambda y: scores[y - low])))
    if len(samples) < .65 * (len(grid.columns) - 2):
        return None
    slopes = [(y1 - y0) / (x1 - x0) for i, (x0, y0) in enumerate(samples)
              for x1, y1 in samples[i + 1:]]
    slope = median(slopes)
    intercept = median(y - slope * x for x, y in samples)
    if abs(slope) > .09 or any(abs(y - slope * x - intercept) > .13 * body for x, y in samples):
        return None
    return [max(0, round(slope * (left + right) / 2 + intercept))
            for left, right in zip(grid.columns, grid.columns[1:])]


def _cell_crops(grid, shape, *, header_tops=None):
    height, width = shape
    gh, gw = grid.horizontal.shape
    for index, (top, bottom) in enumerate(zip(grid.edges, grid.edges[1:])):
        row = []
        for column, (left, right) in enumerate(zip(grid.columns, grid.columns[1:])):
            pad = max(2, round(.09 * (right - left)))
            inner = grid.horizontal[:, left + pad:right - pad]
            edges = []
            for guess in (top, bottom):
                reach = max(6, round(.024 * gh))
                low = max(0, guess - reach)
                scores = inner[low:guess + reach + 1].mean(axis=1)
                hits = np.flatnonzero(scores >= .72)
                selected = min(hits, key=lambda i: abs(low + i - guess)) if len(hits) else guess - low
                edges.append(low + selected)
            a, b = edges
            if index == 0 and header_tops is not None:
                a = header_tops[column]
            if b - a < 8:
                a, b = top, bottom
            row.append((round(left * width / gw), round(a * height / gh),
                        round(right * width / gw), round(b * height / gh)))
        yield row


_NUMBER = re.compile(r"[+−]?(?:[0-9]{1,4}(?:[.,/][0-9]+)?|[0-9]{0,4}½)°?")
_NUMERIC_GLYPHS = str.maketrans("–—-º⁄₀₁₂₃₄₅₆₇₈₉", "−−−°/0123456789")
_NOTE_DIGITS = str.maketrans("123456789", "¹²³⁴⁵⁶⁷⁸⁹")


def _isolate_ink(tile, *, darker=False):
    if min(tile.shape) < 5:
        return tile
    threshold, ink = cv2.threshold(tile, 0, 1, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    if darker:
        ink = (tile < .90 * threshold).astype(np.uint8)
    height, width = ink.shape
    _, labels, stats, _ = cv2.connectedComponentsWithStats(ink)
    keep = np.zeros(len(stats), dtype=np.uint8)
    for label, (x, y, w, h, area) in enumerate(stats[1:], 1):
        border = (x <= .07 * width or x + w >= .93 * width) and h >= .55 * height
        border |= w >= .58 * width and (h < .12 * height or y <= 1 or y + h >= height - 1)
        keep[label] = not border and area >= 3
    mask = keep[labels]
    ys, xs = np.nonzero(mask)
    if not len(xs):
        return tile
    return 255 - 255 * mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


def _numeric_value(text):
    value = re.sub(r"\s+", "", text).translate(_NUMERIC_GLYPHS)
    value = re.sub(r"¹/2(?=°?$)", "½", value)
    value = re.sub(r"^([+−]?)1/2(°?)$", r"\1½\2", value)
    return value if _NUMBER.fullmatch(value) else ""


def _numeric_ink(tile, *, dark=False):
    """Find the row of ink within a cell, filtering residual printed rules."""
    if min(tile.shape) < 8:
        return None
    threshold, _ = cv2.threshold(tile, 0, 1, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    ink = (tile < threshold * (.89 if dark else .97)).astype(np.uint8)
    height, width = ink.shape
    _, labels, stats, _ = cv2.connectedComponentsWithStats(ink)
    usable = [(i, a, b, w, h, area) for i, (a, b, w, h, area) in enumerate(stats[1:], 1)
              if area >= 4 and not (w >= .60 * width and h < .12 * height)
              and not (h >= .63 * height and w <= .14 * width)
              and not (h <= .09 * height and (b <= 1 or b + h >= height - 1))]
    main = [item for item in usable if .10 * height <= item[4] <= .67 * height]
    if not main:
        return None
    # A table-rule fragment may extend through the crop. Require a compact
    # band of glyphs and leave marks immediately above and below the digit.
    core = max(main, key=lambda item: (
        sum(other[5] for other in main if abs(other[2] + other[4] / 2 - item[2] - item[4] / 2)
            <= .38 * max(other[4], item[4])),
        item[5],
    ))
    _, _, y, _, h, _ = core
    keep = [i for i, _, b, _, bh, _ in usable if b + bh >= y - .28 * h and b <= y + 1.24 * h]
    return np.isin(labels, keep).astype(np.uint8)


def _ink_image(ink):
    y, x = np.nonzero(ink)
    if not len(x):
        return None
    return 255 - 255 * ink[y.min():y.max() + 1, x.min():x.max() + 1]


def _printed_sign(ink, height):
    bars = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((1, max(5, round(.66 * height) | 1)), np.uint8))
    glyphs = _glyph_boxes(ink)
    if not glyphs:
        return "", 0
    left, top = min(box[0] for box in glyphs), min(box[1] for box in glyphs)
    right = max(box[2] for box in glyphs)
    candidates = [(a, b, c, d) for a, b, c, d in _glyph_boxes(bars)
                  if a <= left + .21 * height and c <= right - .20 * height
                  and top + .27 * height <= (b + d) / 2 <= top + .85 * height
                  and d - b <= .30 * height and c - a >= 2.2 * (d - b)]
    if len(candidates) != 1:
        return "", 0
    a, b, c, d = candidates[0]
    middle = ink[:, a + (c - a) // 3:a + 2 * (c - a) // 3 + 1]
    above = middle[max(0, b - round(.48 * height)):b].sum(axis=0)
    below = middle[d:d + round(.48 * height)].sum(axis=0)
    return ("+" if np.max(np.minimum(above, below), initial=0) >= .21 * height else "−"), c


def _printed_degree(ink, height):
    """Find a small raised ring, including one touching the preceding digit."""
    boxes = _glyph_boxes(ink)
    if not boxes:
        return 0
    a, b, c, d = boxes[-1]
    top = min(box[1] for box in boxes)
    left = min(box[0] for box in boxes)
    if b <= top + .24 * height and _degree_ring(ink, boxes[-1], height):
        return a
    # The loop of a normal digit has ink under it. A degree mark sits
    # to its right, without any descender in the same columns.
    contours, tree = cv2.findContours(ink, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if tree is None:
        return 0
    for contour, (_, _, _, parent) in reversed(list(zip(contours, tree[0], strict=True))):
        x, y, w, h = cv2.boundingRect(contour)
        if (parent < 0 or not .12 * height <= h <= .53 * height or not .52 <= w / h <= 1.6
                or y > top + .26 * height or c - (x + w) > .26 * height or x < left + .53 * height
                or np.count_nonzero(ink[y + h + round(.17 * height):, x:x + w]) > .13 * height * w):
            continue
        return x
    return 0


def _read_cell_parts(tile, digits):
    """Read the baseline digits separately from an independently measured sign or degree."""
    for dark in (True, False):
        ink = _numeric_ink(tile, dark=dark)
        if ink is None:
            continue
        boxes = _glyph_boxes(ink)
        height = max((d - b for _, b, _, d in boxes), default=0)
        if height < 8:
            continue
        sign, start = _printed_sign(ink, height)
        end = _printed_degree(ink, height)
        text = _ink_image(ink[:, start:end or None])
        if text is None:
            continue
        raw, confidence = read_crop(text, mode=8, language="eng")
        value = _numeric_value(raw)
        if value and confidence >= 40 and (sign or end):
            normalized = value if not sign else sign + value.lstrip("+−")
            return normalized.rstrip("°") + ("°" if end or value.endswith("°") else ""), bool(sign)
        # A digit touching a degree or sign can leave a little projecting
        # stroke. The roomier unsegmented pass below still sees that ink.
        full = _ink_image(ink)
        raw, confidence = read_crop(full, mode=7, language="eng")
        value = _numeric_value(raw)
        if value and confidence >= 50:
            normalized = value if not sign else sign + value.lstrip("+−")
            return normalized.rstrip("°") + ("°" if end or value.endswith("°") else ""), bool(sign)
        if end:
            # An outlined degree mark can be attached to the digit. Keep
            # the gray edges of the remaining digit and its quiet margin.
            mask = ink[:, start:end]
            ys, xs = np.nonzero(mask)
            window = np.s_[max(0, ys.min() - 3):ys.max() + 4, max(0, xs.min() - 3):xs.max() + 4]
            keep = cv2.dilate(mask, np.ones((5, 5), np.uint8))[window] > 0
            gray = np.where(keep, tile[:, start:end][window], 255).astype(np.uint8)
            digits_only = {"language": "eng", "whitelist": "0123456789"}
            value, confidence = read_crop(gray, mode=8, **digits_only)
            if value.isdecimal() and confidence >= 65 and (sign or value == "0"):
                return sign + value + "°", bool(sign)
            value, confidence = read_crop(gray, mode=7, **digits_only)
            if value.isdecimal() and confidence >= 45 and sign:
                check, score = read_crop(gray, mode=10, **digits_only)
                if value == check and score >= 45:
                    return sign + value + "°", True
        if digits:
            measured = _read_printed_number(tile, digits, darker=dark)
            if measured:
                return (measured if not sign else sign + measured.lstrip("+−")), bool(sign)
    return "", False


def _select_cell_number(value, detailed, measured_sign):
    if not detailed:
        return value
    if not value:
        return detailed
    before = re.sub(r"[^0-9½]", "", value)
    after = re.sub(r"[^0-9½]", "", detailed)
    if before == after:
        sign = detailed[:1] if measured_sign else value[:1] if value[:1] in "+−" else detailed[:1]
        unit = "°" if value.endswith("°") or detailed.endswith("°") else ""
        return (sign if sign in "+−" else "") + detailed.lstrip("+−").rstrip("°") + unit
    if detailed.endswith("°") and not value.endswith("°"):
        return detailed
    if measured_sign and value[0] not in "+−" and before[1:] == after:
        return detailed
    return value


def _read_fraction_cell_digit(gray):
    options = {"language": "eng", "whitelist": "0123456789"}
    # Small bevelled digits often have filled gaps after scanning. Shrink
    # the dark stroke before attempting the isolated digit.
    thinner = cv2.dilate(gray, np.ones((2, 2), np.uint8))
    digit, confidence = read_crop(thinner, mode=8, **options)
    if len(digit) == 1 and digit.isdecimal() and confidence >= 78:
        return digit
    digit, confidence = read_crop(gray, mode=7, **options)
    if len(digit) == 1 and digit.isdecimal() and confidence >= 82:
        return digit
    value = read_fraction_digits(gray)
    if len(value) == 1 and value in {"0", "1"}:
        return value
    # The top serif of a printed 1 is often broken off and OCR sees a
    # stroke rather than a character. Verify the whole upright silhouette.
    _, ink = cv2.threshold(gray, 0, 1, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    ys, xs = np.nonzero(ink)
    if xs.size:
        glyph = ink[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
        h, w = glyph.shape
        if h >= 8 and .24 <= w / h <= .56 and glyph[:, w // 4:3 * w // 4 + 1].mean(axis=0).max() >= .86:
            return "1"
    return ""


def _read_cell_half(gray):
    """Recover a printed half, including its optional whole number."""
    h, w = gray.shape
    tile = gray[round(.13 * h):round(.91 * h), round(.06 * w):round(.94 * w)]
    if min(tile.shape) < 12:
        return "", False
    _, raw = cv2.threshold(tile, 0, 1, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(raw)
    kept = [i for i, (_, _, width, height, area) in enumerate(stats[1:], 1)
            if area >= 7 and 4 <= height <= .48 * h and width < .58 * w]
    ink = np.isin(labels, kept).astype(np.uint8)
    height = max((d - b for _, b, _, d in _glyph_boxes(ink)), default=0)
    if height < 8:
        return "", False
    sign, left = _printed_sign(ink, height)
    if not sign:
        return "", False
    degree_at = _printed_degree(ink, height)
    ys, xs = np.nonzero(ink[:, left:degree_at or None])
    if not xs.size:
        return "", False
    start = left + int(xs.min())
    crop = tile[ys.min():ys.max() + 1, start:left + xs.max() + 1]
    readings = []
    mixed = 0
    for contrast in (9, 6, 14):
        part = bevelled_fraction_crops(crop, contrast)
        if part is None:
            continue
        prefix = crop[:, :part.left]
        if prefix.shape[1] >= .32 * height:
            _, prefix_ink = cv2.threshold(prefix, 0, 1, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
            if any(d - b >= .61 * height and c - a >= .19 * height
                   for a, b, c, d in _glyph_boxes(prefix_ink)):
                mixed += 1
        numerator = _read_fraction_cell_digit(part.numerator)
        denominator = _read_fraction_cell_digit(part.denominator)
        if (numerator, denominator) != ("1", "2"):
            continue
        whole = ""
        if prefix.shape[1] >= .32 * height:
            whole = read_fraction_digits(prefix)
            if not whole:
                continue
        if not degree_at:
            tail = ink[:, start + part.right:]
            degree_at = any(_degree_ring(tail, box, height) for box in _glyph_boxes(tail)
                            if box[1] <= ys.min() + .30 * height)
        readings.append(sign + whole + "½" + ("°" if degree_at else ""))
    return (readings[0] if len(readings) >= 2 and len(set(readings)) == 1 else ""), mixed >= 2


def _read_number(tile, header):
    allowed = "0123456789" if header else "0123456789+−-.°/,½"
    valid = str.isdecimal if header else bool
    value, confidence = read_crop(tile, mode=7, language="eng", whitelist=allowed)
    first = _numeric_value(value)
    if valid(first) and confidence >= (25 if header else 56):
        return first
    clean = _isolate_ink(tile)
    other, score = read_crop(clean, mode=8, language="eng", whitelist=allowed)
    second = _numeric_value(other)
    if valid(second) and (score >= 36 or second == first):
        return second
    if not header:
        third, score = read_crop(clean, mode=10, language="eng")
        third = _numeric_value(third)
        if third and (score >= 48 or third in {first, second}):
            return third
    return first if valid(first) and confidence >= 25 else ""


def _glyph_boxes(ink):
    if not ink.size:
        return []
    _, _, stats, _ = cv2.connectedComponentsWithStats(ink)
    return sorted((int(x), int(y), int(x + w), int(y + h)) for x, y, w, h, area in stats[1:] if area >= 4)


def _separate_note(ink, boxes):
    if not 4 <= len(boxes) <= 6:
        return None
    body, (a, b, c, d), (x0, y0, x1, y1) = boxes[:-2], boxes[-2], boxes[-1]
    height = median(bottom - top for _, top, _, bottom in body)
    baseline = median(box[3] for box in body)
    if (height < 8 or any(abs(box[3] - baseline) > .20 * height or box[2] > a for box in body)
            or not .34 * height <= d - b <= .82 * height or d > baseline - .15 * height
            or not (c <= x0 <= c + .42 * height and .38 * height <= y1 - y0 <= 1.15 * height
                    and x1 - x0 <= .50 * height and y0 <= b + .25 * height)):
        return None
    marker = 255 - 255 * ink[min(b, y0):max(d, y1), a:x1]
    raw, score = read_crop(marker, mode=8, language="eng", whitelist="123456789)")
    if not re.fullmatch(r"[1-9]\)", raw) or score < 55:
        return None
    digit = _read_fraction_cell_digit(255 - 255 * ink[b:d, a:c])
    return (a, digit) if digit == raw[0] else None


def _touching_note(ink, boxes):
    if len(boxes) < 3:
        return None
    right = max(box[2] for box in boxes)
    a, b, c, d = next(box for box in boxes if box[2] == right)
    main = [box for box in boxes if box[2] <= a]
    if len(main) < 2:
        return None
    height = median(sorted((box[3] - box[1] for box in main), reverse=True)[:2])
    baseline = max(box[3] for box in main)
    width, span = c - a, d - b
    if (height < 8 or not 1.13 * height <= span <= 1.63 * height or not .58 * height <= width <= 1.10 * height
            or d - baseline < .16 * height):
        return None
    suffix = ink[b:d, a:c]
    # The closing parenthesis has a rightward bulge, including when its
    # upper stroke touches the raised digit. Measure the outer contour so
    # OCR can see the digit both with and without that stroke.
    outer = np.where(suffix, np.arange(width), -1).max(axis=1)
    band = max(2, span // 6)
    first, middle, last = median(outer[:band]), median(outer[span // 3:2 * span // 3]), median(outer[-band:])
    if first < 0 or last < 0 or middle - max(first, last) < .14 * width:
        return None
    edge = round(first) - max(1, round(.08 * width))
    above = suffix[:round(.60 * height), :edge]
    if edge < 5 or np.count_nonzero(above) < 8:
        return None
    narrow = suffix[:, :edge - max(1, round(.08 * width))]
    raw, score = read_crop(255 - 255 * narrow, mode=8, language="eng", whitelist="123456789")
    digit, digit_score = read_crop(255 - 255 * above, mode=7, language="eng", whitelist="123456789")
    if not re.fullmatch(r"[1-9]", digit) or raw != digit or min(score, digit_score) < 50:
        return None
    return a, digit


def _read_cell_note(tile, prior):
    """Read a raised digit only when the accompanying parenthesis is visible."""
    ink = (_isolate_ink(tile) < 128).astype(np.uint8)
    boxes = _glyph_boxes(ink)
    note = _separate_note(ink, boxes) or _touching_note(ink, boxes)
    if note is None:
        return ""
    position, digit = note
    plain = _ink_image(ink[:, :position])
    if plain is None:
        return ""
    options = {"language": "eng", "whitelist": "0123456789"}
    main, main_score = read_crop(plain, mode=7, **options)
    other, other_score = read_crop(plain, mode=8, **options)
    if (1 <= len(main) <= 4 and main.isdecimal() and main == other
            and min(main_score, other_score) >= 55 and (not prior or main == prior)):
        return main + digit.translate(_NOTE_DIGITS) + ")"
    return ""


def _numeric_examples(tile, value, digits):
    for darker in (False, True):
        ink = (_isolate_ink(tile, darker=darker) < 128).astype(np.uint8)
        boxes = _glyph_boxes(ink)
        if not boxes:
            continue
        height = max(y1 - y0 for _, y0, _, y1 in boxes)
        boxes = [box for box in boxes if box[3] - box[1] >= .6 * height]
        if len(boxes) == len(value):
            for char, box in zip(value, boxes, strict=True):
                x0, y0, x1, y1 = box
                if y1 - y0 >= 8 and .19 <= (x1 - x0) / (y1 - y0) <= 1.05:
                    digits.setdefault(char, []).append((_shape(ink, box), (x1 - x0) / (y1 - y0)))


def _leading_sign(ink, box, normal_height):
    x0, y0, x1, y1 = box
    h, w = y1 - y0, x1 - x0
    if h <= .24 * normal_height and w >= 2.1 * h:
        return "−"
    if .45 * normal_height <= h <= 1.15 * normal_height and .7 <= w / h <= 1.4:
        glyph = ink[y0:y1, x0:x1]
        if (glyph[h // 3:2 * h // 3].mean(axis=1).max() >= .72
                and glyph[:, w // 3:2 * w // 3].mean(axis=0).max() >= .72
                and glyph.mean() < .57):
            return "+"
    return ""


def _degree_ring(ink, box, normal_height):
    x0, y0, x1, y1 = box
    h, w = y1 - y0, x1 - x0
    if not .16 * normal_height <= h <= .57 * normal_height or not .55 <= w / h <= 1.65:
        return False
    background = 1 - np.pad(ink[y0:y1, x0:x1], 1)
    count, _, stats, _ = cv2.connectedComponentsWithStats(background, connectivity=4)
    return count == 3 and stats[2][-1] >= 2


def _slash(ink, box):
    x0, y0, x1, y1 = box
    glyph = ink[y0:y1, x0:x1]
    ys, xs = np.nonzero(glyph)
    return (x1 - x0 >= 3 and y1 - y0 >= 5 and glyph.mean() < .65
            and np.corrcoef(xs, ys)[0, 1] < -.72)


def _read_printed_number(tile, digits, *, darker=False):
    """Read large digits and separately printed signs, halves and degree marks."""
    ink = (_isolate_ink(tile, darker=darker) < 128).astype(np.uint8)
    boxes = _glyph_boxes(ink)
    if not boxes:
        return ""
    height = max(y1 - y0 for _, y0, _, y1 in boxes)
    if height < 8:
        return ""
    sign = _leading_sign(ink, boxes[0], height) if len(boxes) >= 2 else ""
    if sign:
        boxes = boxes[1:]
    degree = len(boxes) >= 2 and _degree_ring(ink, boxes[-1], height)
    if degree:
        boxes = boxes[:-1]
    if len(boxes) >= 3 and _slash(ink, boxes[-2]):
        upper, lower = boxes[-3], boxes[-1]
        if (upper[1] + upper[3] < lower[1] + lower[3] - .42 * height
                and _read_digit(ink, upper, digits) == "1" and _read_digit(ink, lower, digits) == "2"):
            fraction = "½"
            boxes = boxes[:-3]
        else:
            return ""
    else:
        fraction = ""
    body = [_read_digit(ink, box, digits) if box[3] - box[1] >= .65 * height else "" for box in boxes]
    if not all(body) or not (body or fraction):
        return ""
    return sign + "".join(body) + fraction + ("°" if degree else "")


def _aligned_headers(candidates, minimum, agreement):
    offsets = [number - index for index, readings in enumerate(candidates) for number in readings]
    if not offsets:
        return None
    counts = {offset: offsets.count(offset) for offset in set(offsets)}
    top = max(counts.values())
    best = [offset for offset, count in counts.items() if count == top]
    if (len(best) != 1 or top < minimum * len(candidates)
            or top < agreement * sum(bool(readings) for readings in candidates)):
        return None
    offset, = best
    return [str(offset + index) if offset + index in readings else ""
            for index, readings in enumerate(candidates)]


def _read_grid(gray, grid, audit, *, allow_vision=False):
    header_tops = _short_header_tops(grid)
    boxes = list(_cell_crops(grid, gray.shape, header_tops=header_tops))
    former_header = next(_cell_crops(grid, gray.shape)) if header_tops is not None else None
    result = []
    digits = {}
    mixed_cells = set()
    candidates = []
    for index, row in enumerate(boxes):
        values = []
        for column, (x0, y0, x1, y1) in enumerate(row):
            wide = column == 0
            px = max(2, round(.11 * (x1 - x0)))
            py = max(2, round(.10 * (y1 - y0)))
            tile = gray[y0 + py:y1 - py, x0 + px:x1 - px]
            if wide:
                value, confidence = read_crop(tile, mode=6, language="rus")
                value = value.strip(" |")
                if allow_vision and (confidence < 65 or re.search(r"[^А-Яа-яЁё\s.(),\-]", value)):
                    # The padding used to isolate digits can cut the
                    # first or last letter of a label flush to the rule.
                    inset = max(2, round(.025 * (x1 - x0)))
                    wide_tile = gray[y0 + py:y1 - py, x0 + inset:x1 - inset]
                    wider, score = read_crop(wide_tile, mode=6, language="rus")
                    wider = wider.strip(" |")
                    if score >= max(58, confidence) and re.fullmatch(r"[А-Яа-яЁё\s.(),\-]{4,80}", wider):
                        value, confidence = wider, score
                value = re.sub(r"(?<=[а-яёА-ЯЁ])-\s+(?=[а-яё])", "", value)
                values.append(value.rstrip(" .") + "." if value and confidence >= 25 else "")
            else:
                value = _read_number(tile, index == 0)
                if index == 0:
                    observations = {int(value)} if value.isdecimal() else set()
                    if former_header and y0 < former_header[column][1] - py:
                        left, top, right, bottom = former_header[column]
                        pad = max(2, round(.10 * (bottom - top)))
                        former = _read_number(gray[top + pad:bottom - pad, left + px:right - px], header=True)
                        if former.isdecimal():
                            observations.add(int(former))
                    candidates.append(observations)
                elif index == 1:
                    value = _select_cell_number(value, *_read_cell_parts(tile, digits))
                    half, mixed = _read_cell_half(gray[y0:y1, x0:x1])
                    value = half or value
                    if mixed:
                        mixed_cells.add(column)
                    if not value or value.isdecimal():
                        margin = max(2, round(.05 * (x1 - x0)))
                        value = _read_cell_note(gray[y0 + py:y1 - py, x0 + margin:x1 - margin], value) or value
                values.append(value)
        result.append(values)
        audit.append({"recognized": sum(bool(value) for value in values), "cells": len(row)})
        if index == 0:
            minimum = .33 if allow_vision else .6
            agreement = .55 if allow_vision and former_header else .7
            identifiers = _aligned_headers(candidates, minimum, agreement)
            if identifiers is None:
                return None
            for value, observed, (x0, y0, x1, y1) in zip(identifiers, values[1:], row[1:], strict=True):
                if value and value == observed:
                    px = max(2, round(.11 * (x1 - x0)))
                    py = max(2, round(.10 * (y1 - y0)))
                    _numeric_examples(gray[y0 + py:y1 - py, x0 + px:x1 - px], value, digits)
            values[1:] = identifiers
    if not allow_vision and sum(bool(value) for value in result[1][1:]) < max(2, .20 * (len(boxes[1]) - 1)):
        return None
    return boxes, result, mixed_cells


def _insert_grid(container, gray, page_width, offset, boxes, values, page_size, *, leader_rows=()):
    height = gray.shape[0]

    def source_rect(box):
        x0, y0, x1, y1 = box
        return NormalizedRect((x0 + offset) / page_width, y0 / height, (x1 + offset) / page_width, y1 / height)

    rect = source_rect((boxes[0][0][0], min(b[1] for b in boxes[0]), boxes[0][-1][2],
                        max(b[3] for b in boxes[-1])))
    covered, measured_lines = {}, []
    for block in container.children:
        if not isinstance(block, UnknownBlock) or block.is_tombstoned:
            continue
        matched = []
        for line in block.inlines:
            if not line.visual_layout or not (box := line.visual_layout.bounding_box):
                continue
            if (rect.x0 - .004 <= box.x0 and box.x1 <= rect.x1 + .004
                    and rect.y0 <= (box.y0 + box.y1) / 2 <= rect.y1):
                matched.append(id(line))
                measured_lines.append((box.y0, (line.metadata or {}).get("source_words") or []))
        if matched:
            covered[id(block)] = matched
    if not covered:
        return False

    xs = [box[0] for box in boxes[0]] + [boxes[0][-1][2]]
    ys = [min(box[1] for box in row) for row in boxes] + [max(box[3] for box in boxes[-1])]
    cells = [BoxCell(r, c, 1, 1, box, None, (True, True, True, True))
             for r, row in enumerate(boxes) for c, box in enumerate(row)]
    table = _table_from_box_grid(BoxGrid(xs, ys, cells), 0, page_width, height)
    table.visual_layout.bounding_box = rect
    table.metadata.update(page_pt=list(page_size), extraction_method="scan_ruled_table")
    for r, row in enumerate(table.grid):
        for c, cell in enumerate(row):
            cell.visual_layout.bounding_box = source_rect(boxes[r][c])
            cell.content[0].inlines[0].spans[0].text = values[r][c]
            if c == 0 and r in leader_rows:
                bounds = cell.visual_layout.bounding_box
                lines = [[w for w in words if bounds.x0 <= (w["bbox"][0] + w["bbox"][2]) / 2 < bounds.x1
                          and bounds.y0 <= (w["bbox"][1] + w["bbox"][3]) / 2 < bounds.y1]
                         for _, words in sorted(measured_lines, key=lambda row: row[0])]
                if fragments := positioned_wrapped_label(values[r][c], [line for line in lines if line]):
                    cell.metadata["positioned_label_lines"] = fragments
            if not values[r][c]:
                cell.metadata["ocr_unread"] = True
    first = next(block for block in container.children if id(block) in covered)
    table.id = derive_composite_id("numeric-scan-table", first.id, str(rect.y0))
    table.parent_container_id = container.id
    table.provenance_info = first.provenance_info
    container.children.insert(container.children.index(first), table)
    for block in container.children:
        if id(block) not in covered:
            continue
        rest = [line for line in block.inlines if id(line) not in covered[id(block)]]
        if rest:
            block.inlines = rest
            rects = [line.visual_layout.bounding_box for line in rest if line.visual_layout]
            if rects and block.visual_layout:
                block.visual_layout.bounding_box = NormalizedRect(min(b.x0 for b in rects), min(b.y0 for b in rects),
                                                                max(b.x1 for b in rects), max(b.y1 for b in rects))
        else:
            block.is_tombstoned = True
            block.metadata["tombstone_reason"] = "merged_into_scan_ruled_table"
    return True


def recover_numeric_grids(doc, gray, page_size, binding_cut=None, *, vision=None, scan_label=None):
    height, width = gray.shape
    cut = round(width * binding_cut / 1000) if binding_cut else None
    spans = [(0, cut), (cut, width)] if cut else [(0, width)]
    containers = [node for node in walk(doc) if isinstance(node, ContainerUnit) and not node.is_tombstoned]
    audit = []
    for offset, end in spans:
        side = gray[:, offset:end]
        size = min(1, 850 / height)
        preview = cv2.resize(side, None, fx=size, fy=size, interpolation=cv2.INTER_AREA)
        for grid in _grids(preview):
            candidate = {"rows": [], "inserted": False}
            audit.append(candidate)
            reading = _read_grid(side, grid, candidate["rows"], allow_vision=vision is not None)
            if reading is None:
                continue
            boxes, values, mixed_cells = reading
            if vision:
                known = sum(bool(value) for value in values[0][1:])
                columns = len(values[0]) - 1
                weak = known < .6 * columns
                candidate["vision"] = reread_numeric_cells(side, boxes, values, vision, mixed_cells=mixed_cells,
                                                          weak_grid=weak)
                # The two views must restore the same minimum header
                # coverage required to insert a native numeric table.
                if weak and sum(bool(value) for value in values[0][1:]) < .6 * columns:
                    continue
                if sum(bool(value) for value in values[1][1:]) < max(2, .20 * columns):
                    continue
            leader_rows = set()
            for index, (row, cells) in enumerate(zip(values, boxes, strict=True)):
                x0, y0, x1, y1 = cells[0]
                dx, dy = max(2, round(.023 * (x1 - x0))), max(2, round(.077 * (y1 - y0)))
                label = read_leader_label(side[y0 + dy:y1 - dy, x0 + dx:x1 - dx])
                if not label and index == 1 and scan_label is not None:
                    pady = max(2, round(.043 * (y1 - y0)))
                    label = read_short_leader_label(
                        scan_label(NormalizedRect((offset + x0 + pad) / width, (y0 + pady) / height,
                                                  (offset + x1 - pad) / width, (y1 - pady) / height))
                        for pad in (max(1, round(.007 * (x1 - x0))), max(2, round(.028 * (x1 - x0))))
                    )
                if label:
                    row[0] = label
                    leader_rows.add(index)
            if scan_label is not None and re.search(r"-[\s.]*$", values[0][0]):
                x0, top, x1, divider = boxes[0][0]
                _, _, _, bottom = boxes[1][0]
                tile = scan_label(NormalizedRect((offset + x0) / width, top / height,
                                                 (offset + x1) / width, bottom / height))
                recovered = read_sloped_row_labels(tile, (divider - top) / (bottom - top))
                if recovered:
                    labels, separator = recovered
                    low, high = sorted(round(top + fraction * (bottom - top)) for fraction in separator)
                    boxes[0][0] = x0, top, x1, high
                    boxes[1][0] = x0, low, x1, bottom
                    values[0][0], values[1][0] = labels
            for container in containers:
                if _insert_grid(container, side, width, offset, boxes, values, page_size, leader_rows=leader_rows):
                    candidate["inserted"] = True
                    break
    return audit
