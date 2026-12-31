"""Verify damaged Cyrillic letters in isolated scan words."""

import re
from collections import Counter
from os.path import commonprefix
from statistics import median

import cv2
import numpy as np

from src.corpus.local_ocr import read_crop, russian_dictionary
from src.corpus.ocr_layout import flatten_scan_light


_WORD = re.compile(r"([а-яё]{5,24})([.,;:!?]?)$", re.I)
_CONFUSABLE = {"н": "пи", "п": "н", "и": "н"}
_BINDING_WORD = re.compile(r"([а-яё]{2,22}|\d{1,6})([.,;:]?)", re.I)
_PROSE_TOKEN = re.compile(r"[а-яё]+[.,;:]?", re.I)


def _read_word(gray, box, padding):
    height, width = gray.shape
    x0, y0, x1, y1 = [round(value * size / 1000) for value, size in zip(
        (box[0] - padding, box[1] - padding - 1, box[2] + padding, box[3] + padding + 1),
        (width, height) * 2, strict=True)]
    tile = gray[max(0, y0):y1, max(0, x0):x1]
    if min(tile.shape) < 12:
        return []
    tile = flatten_scan_light(tile)
    return [read_crop(tile, mode=mode, language="rus") for mode in (7, 8)]


def restore_scan_prose(lines, render_detail):
    """Require a dictionary correction and optical agreement on the source crop."""
    detail = reduced = None
    restored = 0
    with russian_dictionary() as known:
        if known is None:
            return 0
        for line in lines:
            words = line.get("source_words", [])
            if sum(bool(_WORD.fullmatch(word["text"])) for word in words) < 3:
                continue
            for word in words:
                match = _WORD.fullmatch(word["text"])
                if not match or known(value := match[1].casefold()):
                    continue
                choices = {value[:i] + alternative + value[i + 1:] for i, letter in enumerate(value)
                           for alternative in _CONFUSABLE.get(letter, "")}
                lexical = [choice for choice in choices if known(choice)]
                if len(lexical) != 1:
                    continue
                expected, = lexical
                if detail is None:
                    detail = render_detail()
                    reduced = cv2.resize(detail, None, fx=.88, fy=.88, interpolation=cv2.INTER_AREA)
                votes = set()
                for image in (detail, reduced):
                    for padding in (1, 2, 3):
                        if any(score >= 38 and text.strip(".,;:!?‘’`").casefold() == expected
                               for text, score in _read_word(image, word["bbox"], padding)):
                            votes.add((image.shape, padding))
                if len(votes) >= 2:
                    word["text"] = (expected.capitalize() if match[1][0].isupper() else expected) + match[2]
                    line["text"] = " ".join(item["text"] for item in words)
                    restored += 1
    return restored


def _binding_observations(tile):
    reduced = cv2.resize(tile, None, fx=.64, fy=.64, interpolation=cv2.INTER_AREA)
    for view in (tile, flatten_scan_light(tile), reduced):
        for mode in (7, 8):
            reading, confidence = read_crop(view, mode=mode, language="rus")
            word = _BINDING_WORD.fullmatch(reading.strip(" _|]"))
            if word and confidence >= 65:
                yield word[1], word[2]


def _extended_ink(tile, box, last):
    """Find the extra strokes next to the old word in a flattened crop."""
    gray = flatten_scan_light(tile)
    _, mask = cv2.threshold(gray, 0, 1, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    h, w = mask.shape
    left, _, right, _ = box
    start = round(w * (last - left) / (right - left))
    inner_top, inner_bottom = round(.14 * h), round(.86 * h)
    ys, xs = np.nonzero(mask[inner_top:inner_bottom, start:])
    if len(xs) < max(5, round(.10 * h)) or len(set(xs)) < max(2, round(.045 * h)):
        return last
    return min(right, left + round((start + max(xs) + 1) * (right - left) / w))


def _punctuation_below_number(tile, limit):
    """Distinguish the descending ink of a comma from a baseline dot."""
    _, ink = cv2.threshold(flatten_scan_light(tile), 0, 1, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    _, _, stats, _ = cv2.connectedComponentsWithStats(ink)
    digit = max((box for box in stats[1:] if box[0] < limit), key=lambda box: box[4], default=None)
    if digit is None:
        return False
    x0, y0, width, height, _ = digit
    if height < .40 * tile.shape[0]:
        return False
    baseline = y0 + height
    return any(
        x0 + width <= x <= x0 + width + .42 * height
        and .08 * height <= y - baseline <= .35 * height
        and .17 * height <= y + h - baseline <= .42 * height
        and .10 * height <= w <= .34 * height and .09 * height <= h <= .34 * height
        and x >= limit and size >= .16 * h * w
        for x, y, w, h, size in stats[1:]
    )


def _binding_end(word, cut, render_crop, known):
    native = _BINDING_WORD.fullmatch(word["text"])
    if native is None:
        return None
    stem, punctuation = native[1].casefold(), native[2]
    x0, y0, x1, y1 = word["bbox"]
    votes = Counter()
    readings = {}
    for margin in (6, 10, 12):
        box = (max(0, x0 - 1), max(0, y0 - 3), min(cut - 2, x1 + margin),
               min(1000, y1 + (6 if stem.isdecimal() else 3)))
        if box[2] - x1 < 3:
            continue
        tile = render_crop(box)
        if min(tile.shape) < 12 or (right := _extended_ink(tile, box, x1)) <= x1:
            continue
        for candidate, suffix in _binding_observations(tile):
            key = candidate.casefold()
            if stem.isdecimal():
                valid = key == stem and not punctuation
                if valid and _punctuation_below_number(tile, round(tile.shape[1] * (x1 - box[0]) / (box[2] - box[0]))):
                    suffix = ","
                valid = valid and suffix in {",", "."}
            else:
                valid = (0 < len(key) - len(stem) <= 3 and known(key)
                         and (key.startswith(stem) or not known(stem) and len(stem) >= 5
                              and len(commonprefix((key, stem))) >= len(stem) - 1))
            if valid:
                votes[key] += 1
                readings.setdefault(key, []).append((suffix, right))
    candidates = [key for key, count in votes.items() if count >= 2]
    if len(candidates) != 1:
        return None
    key, = candidates
    suffixes = Counter(suffix for suffix, _ in readings[key])
    best, count = suffixes.most_common(1)[0]
    suffix = best if count >= 2 and count > sum(suffixes.values()) - count else punctuation
    if stem.isdecimal() and not suffix:
        return None
    if native[1].isupper():
        key = key.upper()
    elif native[1][0].isupper():
        key = key.capitalize()
    new_right = round(median(value for _, value in readings[key.casefold()]))
    return key + suffix, new_right


def restore_binding_ends(lines, cut, render_crop):
    """Recover clipped final glyphs from the paper shoulder of a scanned spread."""
    restored = 0
    with russian_dictionary() as known:
        if known is None:
            return restored
        for line in lines:
            words = line.get("source_words", [])
            if (len(words) < 5 or line["bbox"][2] - line["bbox"][0] < 165
                    or sum(bool(_PROSE_TOKEN.fullmatch(word["text"])) for word in words) < 4):
                continue
            word = words[-1]
            if not cut - 32 <= word["bbox"][2] <= cut - 6:
                continue
            if result := _binding_end(word, cut, render_crop, known):
                word["text"], word["bbox"][2] = result
                line["bbox"][2] = max(line["bbox"][2], word["bbox"][2])
                line["text"] = " ".join(item["text"] for item in words)
                restored += 1
    return restored
