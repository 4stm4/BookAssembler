"""Read table labels with printed dot leaders and short italic units."""

import re
from collections import defaultdict
from statistics import median

import cv2
import numpy as np

from src.corpus.local_ocr import read_crop, russian_dictionary
from src.corpus.ocr_layout import flatten_scan_light
from src.corpus.text import edit_distance


_UNIT = re.compile(r"\([а-яё]\s+([а-яё])\.\)$", re.I)
_SHORT_LEADER = re.compile(r"([а-яё]+(?:\s+[а-яё]+){1,4})\s*([.·…–—\-\s]+)", re.I)
_ROW_LABEL = re.compile(r"[а-яё]+(?:\s+[а-яё]+){1,4}", re.I)


def _sloped_divider(gray, prior):
    """Locate a rule that descends beyond the numeric row's global boundary."""
    height, width = gray.shape
    _, ink = cv2.threshold(flatten_scan_light(gray), 0, 1, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    segments = cv2.HoughLinesP(ink, 1, np.pi / 360, max(15, round(.34 * width)),
                              minLineLength=.58 * width, maxLineGap=.12 * width)
    if segments is None:
        return None
    ruled = []
    for x0, y0, x1, y1 in segments.reshape(-1, 4):
        dx = x1 - x0
        if dx == 0 or abs(y1 - y0) > .22 * abs(dx):
            continue
        slope = (y1 - y0) / dx
        start = y0 - slope * x0
        end = start + slope * width
        middle = (start + end) / 2
        if (prior + .055 <= middle / height <= min(.73, prior + .27)
                and 0 < min(start, end) < max(start, end) + 1 < height):
            ruled.append((abs(dx), start, end))
    if not ruled:
        return None
    length, start, end = max(ruled)
    agreement = [(a, b) for span, a, b in ruled if span >= .75 * length
                 and max(abs(a - start), abs(b - end)) <= .033 * height]
    return tuple(round(median(positions)) for positions in zip(*agreement, strict=True))


def _clean_label_tile(tile):
    flat = flatten_scan_light(tile)
    height, width = flat.shape
    _, ink = cv2.threshold(flat, 0, 1, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    horizontal = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((1, max(9, round(.48 * width))), np.uint8))
    vertical = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((max(9, round(.64 * height)), 1), np.uint8))
    rules = cv2.dilate(horizontal | vertical, np.ones((3, 3), np.uint8))
    return np.where(rules, 255, tile)


def _read_sloped_band(band, *, header, known):
    readings = defaultdict(set)
    insets = ((.024, .024), (.061, .061)) if header else ((.012, .019), (.016, .028))
    for left, right in insets:
        a, b = (max(2, round(value * band.shape[1])) for value in (left, right))
        tile = band[:, a:-b]
        cleaned = _clean_label_tile(tile)
        reduced = cv2.resize(tile, None, fx=.68, fy=.68, interpolation=cv2.INTER_AREA)
        for view, mode in ((tile, 6), (tile, 11), (cleaned, 6),
                           (flatten_scan_light(cleaned), 6), (reduced, 6)):
            text, confidence = read_crop(view, mode=mode, language="rus")
            if confidence < 57:
                continue
            text = re.sub(r"(?<=[а-яё])-\s+(?:[|‚']\s*)?(?=[а-яё])", "", text, flags=re.I)
            text = " ".join(text.strip(" |'‘’=_—–-").split())
            value = text.rstrip(" .·…—–-")
            if not _ROW_LABEL.fullmatch(value) or not all(known(word.casefold()) for word in value.split()):
                continue
            if header and not text.endswith("."):
                continue
            readings[value + ("." if header else "")].add(left)
    accepted = [value for value, crops in readings.items() if len(crops) >= 2]
    return accepted[0] if len(accepted) == 1 else None


def read_sloped_row_labels(gray, divider):
    """Reread both labels across a physically measured, tilted dividing rule."""
    if min(gray.shape) < 45 or not (separator := _sloped_divider(gray, divider)):
        return None
    height = gray.shape[0]
    first = gray[round(.06 * height):min(separator) - round(.018 * height)]
    second = gray[max(separator) + round(.022 * height):round(.96 * height)]
    if min(first.shape[0], second.shape[0]) < .20 * height:
        return None
    with russian_dictionary() as known:
        if known is None:
            return None
        labels = [_read_sloped_band(band, header=index == 0, known=known)
                  for index, band in enumerate((first, second))]
    return (labels, tuple(y / height for y in separator)) if all(labels) else None


def read_short_leader_label(tiles):
    """Read a short leader as decoration when different crops agree."""
    observed = {}
    with russian_dictionary() as known:
        if known is None:
            return None
        for index, tile in enumerate(tiles):
            if min(tile.shape) < 16:
                continue
            reduced = cv2.resize(tile, None, fx=.68, fy=.68, interpolation=cv2.INTER_AREA)
            for view in (tile, flatten_scan_light(tile), reduced):
                text, score = read_crop(view, mode=6, language="rus")
                match = _SHORT_LEADER.fullmatch(text.strip())
                if not match or score < 58 or len("".join(match[2].split())) < 2:
                    continue
                words = match[1].split()
                # A weak character sometimes divides a physical word into two.
                if len(words) == 3 and not known(words[0].casefold()) and known((words[0] + words[1]).casefold()):
                    words[:2] = [words[0] + words[1]]
                if all(known(word.casefold()) for word in words):
                    observed.setdefault(" ".join(words), set()).add(index)
    accepted = [text for text, crops in observed.items() if len(crops) >= 2]
    return accepted[0] if len(accepted) == 1 else None


def _leader_row(boxes, size):
    dots = [box for box in boxes if box[3] <= .52 * size and box[4] <= .43 * size
            and .48 <= box[3] / box[4] <= 2.1]
    for _, _, y, _, h in dots:
        baseline = y + h / 2
        right = max((x + w for _, x, y, w, h in boxes if h >= .65 * size and y <= baseline <= y + h),
                    default=0)
        run = sorted((x, key) for key, x, y, _, h in dots if x >= right and
                     abs(y + h / 2 - baseline) <= .46 * size)
        if right and len(run) >= 5:
            gaps = np.diff([x for x, _ in run])
            step = median(gaps)
            if .65 * size <= step <= 2.4 * size and np.max(abs(gaps - step)) <= .25 * step:
                return [key for _, key in run], baseline
    return [], 0


def _curved_parenthesis(ink, box, *, opening):
    _, x, y, w, h = box
    glyph = ink[y:y + h, x:x + w]
    if opening:
        glyph = np.fliplr(glyph)
    outer = np.where(glyph, np.arange(w), -1).max(axis=1)
    band = max(2, h // 5)
    return median(outer[h // 3:2 * h // 3]) - max(median(outer[:band]), median(outer[-band:])) >= .21 * w


def _repeated_unit(tile, ink, boxes, baseline, size, letter):
    tall = sorted((box for box in boxes if box[4] >= 1.22 * size and box[3] <= .65 * size
                   and box[2] <= baseline <= box[2] + box[4]), key=lambda box: box[1])
    if len(tall) < 2:
        return False
    left, right = tall[-2:]
    if not (_curved_parenthesis(ink, left, opening=True) and _curved_parenthesis(ink, right, opening=False)):
        return False
    _, x0, y0, w0, h0 = left
    _, x1, y1, _, h1 = right
    inside = sorted((box for box in boxes if x0 + w0 <= box[1] and box[1] + box[3] <= x1
                     and y1 <= box[2] < y1 + h1), key=lambda box: box[1])
    if len(inside) < 4:
        return False
    point = inside[-1]
    if (max(point[3], point[4]) > .34 * size or x1 - point[1] > .38 * size
            or point[2] + point[4] < y1 + .52 * h1):
        return False
    # The word gap after the preposition is larger than any gap inside
    # the abbreviation. The raised or broken strokes remain in the crop.
    end = inside[0][1] + inside[0][3]
    gaps = []
    for _, x, _, w, _ in inside[1:-1]:
        gaps.append((x - end, x))
        end = max(end, x + w)
    gap, start = max(gaps)
    stop = point[1]
    width = stop - start
    if gap < .42 * size or not 1.6 * size <= width <= 3.3 * size:
        return False
    top = min(y0, y1) + round(.09 * min(h0, h1))
    bottom = min(y0 + h0, y1 + h1) - round(.13 * min(h0, h1))
    projection = ink[top:bottom, start:stop].sum(axis=0)
    lo, hi = round(.42 * width), round(.58 * width)
    split = min(range(lo, hi + 1), key=lambda x: (projection[x], abs(x - width / 2)))
    if projection[split] > .21 * size:
        return False
    middle = start + split
    first = read_crop(tile[top:bottom, start - 3:middle + 2], mode=8, language="rus")
    second = read_crop(tile[top:bottom, middle:stop + 1], mode=8, language="rus")
    return all(text == letter and score >= 68 for text, score in (first, second))


def read_leader_label(tile):
    """Discard a measured leader and recover repeated letters before a unit's period."""
    if min(tile.shape) < 16:
        return None
    _, ink = cv2.threshold(tile, 0, 1, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(ink)
    boxes = [(key, *map(int, (x, y, w, h))) for key, (x, y, w, h, area) in enumerate(stats[1:], 1)
             if area >= 5]
    heights = [h for _, _, _, _, h in boxes if .085 * tile.shape[0] <= h <= .42 * tile.shape[0]]
    if len(heights) < 6:
        return None
    size = median(heights)
    leaders, baseline = _leader_row(boxes, size)
    if not leaders:
        return None
    mask = cv2.dilate(np.isin(labels, leaders).astype(np.uint8), np.ones((3, 3), np.uint8))
    value, confidence = read_crop(np.where(mask, 255, tile), mode=6, language="rus")
    value = re.sub(r"(?<=[а-яё])-\s+(?=[а-яё])", "", value.strip(), flags=re.I)
    value = re.sub(r"(?<=\))[\s .·…–—-]+$", "", value)
    if confidence < 65 or not re.fullmatch(r"[а-яё .(),\-]{4,100}", value, re.I):
        return None
    unit = _UNIT.search(value)
    if unit and _repeated_unit(tile, ink, boxes, baseline, size, unit[1]):
        value = value[:unit.end(1)] + unit[1] + value[unit.end(1):]
    return value


def _label_key(value):
    return re.sub(r"[^а-яё0-9]", "", value.casefold())


def _unhyphenated_lines(label, first, second):
    # The canonical label has already been corroborated by isolated OCR of
    # the label column. A legible last word and distinct baselines can anchor
    # the break even when the earlier word is noisy in whole-page OCR.
    prefix, _, tail = label.rpartition(" ")
    observed = _label_key("".join(word["text"] for word in first))
    expected = _label_key(prefix)
    if (len(expected) < 5 or edit_distance(expected, observed) > .45 * max(len(expected), len(observed))
            or _label_key(second[0]["text"]) != _label_key(tail)):
        return None
    top = median((w["bbox"][1] + w["bbox"][3]) / 2 for w in first)
    below = second[0]["bbox"]
    height = max(below[3] - below[1], median(w["bbox"][3] - w["bbox"][1] for w in first))
    if .60 * height <= (below[1] + below[3]) / 2 - top <= 1.9 * height:
        return prefix, tail, 1
    return None


def _hyphenated_lines(label, first, second):
    prefix = " ".join(word["text"] for word in first)
    if not prefix.endswith("-") or not label.casefold().startswith(prefix[:-1].casefold()):
        return None
    tail = label[len(prefix) - 1:]
    if not tail or not tail[0].islower():
        return None
    expected = _label_key(tail)
    choices = []
    observed = ""
    for end in range(1, min(len(second), len(tail.split()) + 2) + 1):
        token = _label_key(second[end - 1]["text"])
        if token:
            observed += token
            choices.append((edit_distance(expected, observed), end))
    choices.sort()
    if not choices or choices[0][0] > max(1, len(expected) // 5):
        return None
    if len(choices) > 1 and choices[0][0] == choices[1][0]:
        return None
    return prefix, tail, choices[0][1]


def positioned_wrapped_label(label, lines):
    """Locate a two-line label using the physical OCR word boxes."""
    for first, second in zip(lines, lines[1:]):
        match = _hyphenated_lines(label, first, second) or _unhyphenated_lines(label, first, second)
        if not match:
            continue
        prefix, tail, end = match
        reading = []
        for value, words in ((prefix, first), (tail, second[:end])):
            boxes = [word["bbox"] for word in words]
            bounds = (min(box[0] for box in boxes), min(box[1] for box in boxes),
                      max(box[2] for box in boxes), max(box[3] for box in boxes))
            reading.append({"text": value, "bbox": [round(v * 1_000_000) for v in bounds]})
        return reading
    return []
