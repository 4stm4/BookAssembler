"""Restore isolated mathematical letters and signs in scanned prose."""

import re
from collections import Counter

import cv2
import numpy as np

from src.corpus.local_ocr import read_crop
from src.corpus.ocr_layout import flatten_scan_light
from src.corpus.printed_math import _crop_bounds, _ink_at


_AXIS = re.compile(r"([xхyуz127])-[оo0][вb8](\.?)", re.I)
_AXIS_WORD = re.compile(r"оси|осп|осей", re.I)
_COORDINATE = re.compile(r"координат[аыеу]", re.I)
_POINT = re.compile(r"([A-ZАВСЕНКМОРТХ])([,;.]?)")
_LATIN = str.maketrans("АВСЕНКМОРТХ", "ABCEHKMOPTX")
_PLUS = re.compile(r"([а-яё]{2,})?-\|-(\d+[°.,]?)?", re.I)
_NOTATION = re.compile(r"\b(?:координат\w*|оси|осп|осей|точк[аиуе]|точек)\b|-\|-", re.I)


def _axis_glyph(gray, word):
    ink, boxes = _ink_at(gray, word["bbox"], padding=.08, uniform_background=True)
    if ink is None:
        return None
    for box in boxes:
        x0, y0, x1, y1 = box
        if not .22 * ink.shape[1] <= x0 <= .51 * ink.shape[1] or y1 - y0 > .55 * (x1 - x0):
            continue
        letter = ink[:, :x0]
        ys, xs = np.nonzero(letter)
        suffix = [(a, b, c, d) for a, b, c, d in boxes if a >= x1 and d - b >= .46 * ink.shape[0]]
        if not len(xs) or len(suffix) != 2:
            continue
        top, bottom = min(ys), max(ys) + 1
        image = letter[top:bottom, min(xs):max(xs) + 1]
        low = max(box[3] for box in suffix)
        height = max(d - b for _, b, _, d in suffix)
        descends = bottom - low >= .26 * height and bottom - top >= 1.22 * height
        shape = cv2.resize(image.astype(np.float32), (24, 24), interpolation=cv2.INTER_AREA)
        return cv2.GaussianBlur(shape, (5, 5), .9), descends
    return None


def _shape_distance(first, second):
    return min(np.abs(first - cv2.warpAffine(
        second, np.float32([[1, 0, dx], [0, 1, dy]]), (24, 24))).mean()
        for dx in range(-2, 3) for dy in range(-2, 3))


def _character(gray, word, whitelist, minimum):
    votes = Counter()
    for uniform in (False, True):
        ink, boxes = _ink_at(gray, word["bbox"], padding=.08, uniform_background=uniform)
        if not boxes:
            continue
        x0, y0, x1, y1 = max(boxes, key=lambda box: (box[2] - box[0]) * (box[3] - box[1]))
        value, score = read_crop(255 - ink[y0:y1, x0:x1] * 255, mode=10, language="eng",
                                 whitelist=whitelist)
        if len(value) == 1 and value in whitelist and score >= minimum:
            votes[value] += 1
    return next((value for value, count in votes.items() if count == 2), None)


def _cross(gray, word):
    ink, boxes = _ink_at(gray, word["bbox"], padding=.08, uniform_background=True)
    for x0, y0, x1, y1 in boxes:
        w, h = x1 - x0, y1 - y0
        if min(w, h) < 9 or not .73 <= w / h <= 1.37:
            continue
        glyph = ink[y0:y1, x0:x1]
        center = glyph[h // 4:3 * h // 4, w // 4:3 * w // 4]
        horizontal = glyph.mean(axis=1)[h // 4:3 * h // 4]
        vertical = glyph.mean(axis=0)[w // 4:3 * w // 4]
        if center.size and max(horizontal) >= .68 and max(vertical) >= .68 and glyph.mean() < .62:
            return True
    return False


def _point_letter(gray, word):
    x0, y0, x1, y1 = _crop_bounds(gray.shape, word["bbox"], .20)
    tile = gray[y0:y1, x0:x1]
    if min(tile.shape) < 5:
        return None
    first, second = (read_crop(view, mode=8, language="eng", whitelist="ABCD")
                     for view in (tile, flatten_scan_light(tile)))
    label, score = first
    return label if len(label) == 1 and label == second[0] and min(score, second[1]) >= 65 else None


def restore_scan_coordinates(lines, render_detail):
    """Correct coordinate notation only where prose identifies its role."""
    if not any(_NOTATION.search(line["text"]) for line in lines):
        return 0
    gray = render_detail()
    measurements = []
    for line in lines:
        words = line.get("source_words", [])
        for index, word in enumerate(words):
            if index and (parsed := _AXIS.fullmatch(word["text"])):
                axis_at = index - (2 if words[index - 1]["text"].casefold() == "же" else 1)
                if axis_at >= 0 and _AXIS_WORD.fullmatch(words[axis_at]["text"]):
                    if reading := _axis_glyph(gray, word):
                        measurements.append((word, words[axis_at], parsed, *reading))
    x_samples = [shape for _, _, parsed, shape, low in measurements if parsed[1].casefold() in "xх" and not low]
    changed = set()

    def update(word, value):
        if word["text"] != value:
            word["text"] = value
            changed.add(id(word))

    for word, noun, parsed, shape, low in measurements:
        old = parsed[1].casefold()
        if low and old in "yу17":
            update(word, "y-ов" + parsed[2])
        elif not low and (old in "xх" or old in "2z" and any(
            _shape_distance(shape, sample) <= (.20 if old == "z" else .25) for sample in x_samples
        )):
            update(word, "x-ов" + parsed[2])
            if noun["text"].casefold() == "осп":
                update(noun, "оси")

    for line in lines:
        words = line.get("source_words", [])
        listing = False
        for index, word in enumerate(words):
            text = word["text"]
            previous = words[index - 1]["text"].casefold() if index else ""
            following = words[index + 1]["text"].casefold() if index + 1 < len(words) else ""
            if _COORDINATE.fullmatch(previous) and following.startswith("равн"):
                if text in {"х", "у"}:
                    update(word, {"х": "x", "у": "y"}[text])
                elif text in {"1", "7", "2"} and (reading := _character(gray, word, "xy", 28)):
                    update(word, reading)
            if (listing or previous in {"точка", "точки", "точке", "точек"}) and (point := _POINT.fullmatch(text)):
                label = point[1].translate(_LATIN)
                if label == "B" and _point_letter(gray, word) == "D":
                    label = "D"
                update(word, label + point[2])
                listing = point[2] == ","
            else:
                listing = False
            if (match := _PLUS.fullmatch(text)) and _cross(gray, word):
                prefix = match[1] + " " if match[1] else ""
                if match[2]:
                    update(word, prefix + "+" + match[2])
                elif re.match(r"\d", following):
                    nxt = words[index + 1]
                    update(word, prefix + "+" + nxt["text"])
                    update(nxt, "")
                    a, b, c, d = word["bbox"]
                    u, v, x, y = nxt["bbox"]
                    word["bbox"] = [min(a, u), min(b, v), max(c, x), max(d, y)]
                else:
                    update(word, prefix + "+")
        if any(id(word) in changed for word in words):
            line["source_words"] = [word for word in words if word["text"]]
            line["text"] = " ".join(word["text"] for word in line["source_words"])
    return len(changed)
