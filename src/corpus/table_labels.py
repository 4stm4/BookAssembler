"""Read table labels with printed dot leaders and short italic units."""

import re
from statistics import median

import cv2
import numpy as np

from src.corpus.local_ocr import read_crop, russian_dictionary
from src.corpus.ocr_layout import flatten_scan_light


_UNIT = re.compile(r"\([а-яё]\s+([а-яё])\.\)$", re.I)
_SHORT_LEADER = re.compile(r"([а-яё]+(?:\s+[а-яё]+){1,4})\s*([.·…–—\-\s]+)", re.I)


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
