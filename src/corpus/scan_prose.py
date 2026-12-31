"""Verify damaged Cyrillic letters in isolated scan words."""

import re
from collections import Counter
from os.path import commonprefix
from statistics import median

import cv2
import numpy as np

from src.corpus.local_ocr import read_crop, russian_dictionary
from src.corpus.ocr_layout import flatten_scan_light
from src.corpus.printed_math import _ink_at
from src.corpus.scan_coordinates import _shape_distance
from src.corpus.text import edit_distance


_WORD = re.compile(r"([а-яё]{5,24})([.,;:!?]?)$", re.I)
_CONFUSABLE = {"н": "пи", "п": "н", "и": "н"}
_BINDING_WORD = re.compile(r"([а-яё]{2,22}|\d{1,6})([.,;:]?)", re.I)
_PROSE_TOKEN = re.compile(r"\(?[а-яё]+[).,;:!?]{0,3}", re.I)
_SPLIT_STEM = re.compile(r"(\(?)([а-яё]{4,18})-$", re.I)
_CROP_WORD = re.compile(r"(\(?)([а-яё]{2,24})([).,;:!?]{0,3})", re.I)
_REPEATED_LETTER = re.compile(r"нп[а-яё]{2}$")
_REFERENCE_MARK = re.compile(r"([1-9])\)([.!?]?)$")
_SUPERSCRIPT = str.maketrans("123456789", "¹²³⁴⁵⁶⁷⁸⁹")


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


def _repeated_letter(gray, box):
    for uniform in (False, True):
        ink, boxes = _ink_at(gray, box, padding=.08, uniform_background=uniform)
        if len(boxes) < 6:
            return False
        height = median(d - b for _, b, _, d in boxes)
        glyphs = []
        for a, b, c, d in boxes:
            if d - b < .68 * height:
                continue
            if glyphs and a < glyphs[-1][2]:
                x, y, u, v = glyphs.pop()
                glyphs.append((x, min(b, y), max(c, u), max(d, v)))
            else:
                glyphs.append((a, b, c, d))
        if len(glyphs) < 5:
            return False
        left, right = glyphs[-4:-2]
        a, b, c, d = left
        x, y, u, v = right
        if not (0 < x - c <= .34 * height and abs(d - v) <= .18 * height
                and .85 <= (c - a) / (u - x) <= 1.18):
            return False
        shapes = []
        for x0, y0, x1, y1 in (left, right):
            tile = ink[y0:y1, x0:x1].astype(np.float32)
            shape = cv2.resize(tile, (24, 24), interpolation=cv2.INTER_AREA)
            if shape[7:17, 7:17].mean() < .18:
                return False
            shapes.append(cv2.GaussianBlur(shape, (5, 5), .9))
        if _shape_distance(*shapes) > .19:
            return False
    return True


def _lexical_candidates(value, known):
    choices = {value[:i] + alternative + value[i + 1:] for i, letter in enumerate(value)
               for alternative in _CONFUSABLE.get(letter, "")}
    return [choice for choice in choices if known(choice)]


def restore_scan_prose(lines, render_detail):
    """Corroborate spelling with independent rereads or matching printed glyphs."""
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
                lexical = _lexical_candidates(value, known)
                repeated = not lexical and not match[2] and _REPEATED_LETTER.search(value)
                if len(lexical) != 1 and not repeated:
                    continue
                if detail is None:
                    detail = render_detail()
                if repeated:
                    if _repeated_letter(detail, word["bbox"]):
                        i = repeated.start() + 1
                        word["text"] = match[1][:i] + "н" + match[1][i + 1:]
                        line["text"] = " ".join(item["text"] for item in words)
                        restored += 1
                    continue
                if reduced is None:
                    reduced = cv2.resize(detail, None, fx=.88, fy=.88, interpolation=cv2.INTER_AREA)
                expected, = lexical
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


def _word_view(tile):
    if min(tile.shape) < 12:
        return
    reduced = cv2.resize(tile, None, fx=.68, fy=.68, interpolation=cv2.INTER_AREA)
    for view in (tile, flatten_scan_light(tile), reduced):
        for mode in (7, 8):
            value, confidence = read_crop(view, mode=mode, language="rus")
            yield value.strip("‘’' `[]|("), confidence


def _word_crop(render_crop, bbox, right, ypad):
    x0, y0, x1, y1 = bbox
    return render_crop((max(0, x0 - 1), max(0, y0 - ypad), min(1000, x1 + right), min(1000, y1 + ypad)))


def _confirmed_word(word, render_crop, predicate, *, extended=False, repeated_phrase=False):
    votes = {}
    margins = ((1, 2), (2, 3), (1, 4))
    if extended:
        trim = max(1, round(.06 * (word["bbox"][2] - word["bbox"][0])))
        margins += ((3, 4), (5, 5), (-trim, 2))
        if repeated_phrase:
            margins += ((-max(trim + 1, round(.105 * (word["bbox"][2] - word["bbox"][0]))), 2),)
    for right, ypad in margins:
        tile = _word_crop(render_crop, word["bbox"], right, ypad)
        for value, score in _word_view(tile):
            match = _CROP_WORD.fullmatch(value.casefold())
            if score >= (62 if repeated_phrase else 53) and match and predicate(match[2]):
                votes.setdefault(match[2], set()).add((right, ypad))
    readings = [value for value, crops in votes.items() if len(crops) >= (1 if repeated_phrase else 2)]
    return readings[0] if len(readings) == 1 else None


def _confirmed_pair(words, index, render_crop, predicate):
    x0, y0 = (min(word["bbox"][i] for word in words) for i in (0, 1))
    x1, y1 = (max(word["bbox"][i] for word in words) for i in (2, 3))
    companion = words[1 - index]["text"].casefold().strip(" ,.;:()")
    votes = {}
    for left, right, top, bottom in ((2, 4, 5, 1), (0, 2, 5, 1), (6, 6, 3, 3), (1, 1, 2, 2)):
        tile = render_crop((max(0, x0 - left), max(0, y0 - top), min(1000, x1 + right), min(1000, y1 + bottom)))
        for text, score in _word_view(tile):
            parts = text.casefold().strip(" ,.;:()").split()
            if (score >= 75 and len(parts) == 2 and parts[1 - index] == companion and predicate(parts[index])):
                votes.setdefault(parts[index], set()).add((left, right))
    readings = [value for value, crops in votes.items() if len(crops) >= 2]
    return readings[0] if len(readings) == 1 else None


def restore_prose_marks(lines, render_detail):
    """Recognize raised reference digits and mathematical minus signs in prose."""
    gray = None
    count = 0
    prior = []
    for line in lines:
        words = line.get("source_words", [])
        for i, word in enumerate(words):
            if word["text"] not in {"-", "–", "—"}:
                continue
            prefix = [w["text"].casefold() for w in words[:i]]
            if (prefix[-2:] == ["со", "знаком"]
                    or prefix == ["ком"] and prior[-2:] == ["со", "зна-"]):
                word["text"] = "−"
                line["text"] = " ".join(item["text"] for item in words)
                count += 1
        prior = [w["text"].casefold() for w in words]
        for previous, word in zip(words, words[1:]):
            mark = _REFERENCE_MARK.fullmatch(word["text"])
            if not mark or not re.fullmatch(r"[а-яё]{3,}", previous["text"], re.I):
                continue
            if gray is None:
                gray = render_detail()
            for uniform in (False, True):
                _, boxes = _ink_at(gray, word["bbox"], padding=.22, uniform_background=uniform)
                if len(boxes) != (3 if mark[2] else 2):
                    break
                (_, top, end, bottom), (left, upper, _, lower) = boxes[:2]
                height = lower - upper
                if not (.32 * height <= bottom - top <= .68 * height and abs(top - upper) <= .17 * height
                        and 0 < left - end <= .35 * height and lower - bottom >= .34 * height):
                    break
            else:
                word["text"] = mark[1].translate(_SUPERSCRIPT) + ")" + mark[2]
                line["text"] = " ".join(item["text"] for item in words)
                count += 1
    return count


def _terminal_comma(tile):
    _, ink = cv2.threshold(flatten_scan_light(tile), 0, 1, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    _, _, stats, _ = cv2.connectedComponentsWithStats(ink)
    glyphs = [tuple(box) for box in stats[1:] if box[4] >= 10]
    if len(glyphs) < 4:
        return False
    tall = [box for box in glyphs if box[3] >= .44 * tile.shape[0]]
    if len(tall) < 3:
        return False
    height = median(box[3] for box in tall)
    base = median(box[1] + box[3] for box in tall)
    mark = max(glyphs, key=lambda box: box[0] + box[2])
    x, y, w, h, _ = mark
    if not (.10 * height <= w <= .54 * height and .16 * height <= h <= .80 * height
            and base - .30 * height <= y <= base + .16 * height and y + h > base + .16 * height):
        return False
    return not any(a < x + w and a + c > x + .25 * w and b + d < y - .08 * height
                   and d <= .40 * height for a, b, c, d, _ in glyphs)


def _has_terminal_comma(word, cut, render_crop):
    if not (cut - 27 <= word["bbox"][2] <= cut - 8):
        return False
    stem = word["text"].casefold()
    confirmed = 0
    for padding in (1, 2, 3):
        tile = _word_crop(render_crop, word["bbox"], padding, padding + 1)
        if min(tile.shape) >= 12 and _terminal_comma(tile) and any(
            value.casefold() == stem + "," and score >= 58 for value, score in _word_view(tile)
        ):
            confirmed += 1
    return confirmed >= 2


def _comma_is_noise(word, render_crop):
    stem = word["text"].casefold().removesuffix(",")
    for margin in (1, 2):
        tile = _word_crop(render_crop, word["bbox"], margin, 2 + margin)
        if (_terminal_comma(tile) or not any(value.casefold() == stem and score >= 72
                                              for value, score in _word_view(tile))):
            return False
    return True


def _following_words(line, next_line):
    if not next_line or not next_line.get("source_words"):
        return []
    x0, y0, x1, y1 = line["bbox"]
    a, b, c, d = next_line["bbox"]
    height = max(y1 - y0, d - b)
    if not (.50 * height <= b - y0 <= 1.75 * height and a <= x0 + height
            and min(c, x1) > max(a, x0)):
        return []
    return next_line["source_words"]


def _confirmed_split_stem(word, next_word, render_crop, known):
    before = _SPLIT_STEM.fullmatch(word["text"])
    following = _CROP_WORD.fullmatch(next_word["text"])
    if not before or not following or following[1] or not following[2][0].islower():
        return None
    stem, ending = before[2].casefold(), following[2].casefold()
    if known(stem + ending) or known(stem + "-" + ending):
        return None
    width = word["bbox"][2] - word["bbox"][0]
    votes = {}
    for right in (-round(.105 * width), -round(.078 * width), 2):
        tile = _word_crop(render_crop, word["bbox"], right, 2 + int(right == 2))
        for value, score in _word_view(tile):
            candidate = value.casefold().rstrip("-:;")
            if (score >= 64 and len(candidate) == len(stem) and edit_distance(stem, candidate) == 1
                    and known(candidate + ending) and not known(candidate + "-" + ending)):
                votes.setdefault(candidate, set()).add(right)
    readings = [value for value, margins in votes.items() if len(margins) >= 2]
    if len(readings) == 1 and _confirmed_word(next_word, render_crop, lambda value: value == ending):
        value, = readings
        return before[1] + (value.capitalize() if before[2][0].isupper() else value) + "-"
    return None


def restore_cropped_prose(lines, cut, render_crop):
    """Use independent local crops to repair spelling and punctuation in prose."""
    count = 0
    phrases = Counter((left["text"].casefold().strip("(,.;:"), right["text"].casefold().strip("(,.;:"))
                      for line in lines for left, right in zip(line.get("source_words", []),
                                                            line.get("source_words", [])[1:]))
    with russian_dictionary() as known:
        if known is None:
            return 0
        for index, line in enumerate(lines):
            words = line.get("source_words", [])
            prose = [word["text"] for word in words if _PROSE_TOKEN.fullmatch(word["text"])]
            if len(prose) < 4 and not (len(prose) >= 2 and any("(" in value and ")" in value for value in prose)):
                continue
            following = _following_words(line, lines[index + 1] if index + 1 < len(lines) else None)
            for i, word in enumerate(words):
                native = _CROP_WORD.fullmatch(word["text"])
                next_text = words[i + 1]["text"].casefold() if i + 1 < len(words) else ""
                repaired = None
                if native:
                    opening, original, punctuation = native.groups()
                    stem = original.casefold()
                    if stem == "па" and next_text in {"оси", "осп"}:
                        repaired = _confirmed_word(word, render_crop, lambda value: value == "на")
                    elif stem == "ве" and opening and next_text.endswith("йте"):
                        repaired = _confirmed_pair(words[i:i + 2], 0, render_crop, lambda value: value == "не")
                    elif i and words[i - 1]["text"].casefold() in {"надо", "нужно", "можно"} and stem.endswith("ская"):
                        adverb = stem[:-2] + "и"
                        repaired = _confirmed_pair(words[i - 1:i + 1], 1, render_crop,
                                                   lambda value: value == adverb)
                    elif len(stem) >= 5 and not known(stem):
                        choices = _lexical_candidates(stem, known)
                        repeated = i and len(choices) == 1 and phrases[
                            (words[i - 1]["text"].casefold(), choices[0])] >= 2
                        repaired = _confirmed_word(word, render_crop, lambda value:
                                                   len(value) == len(stem) and edit_distance(stem, value) <= 2
                                                   and known(value), extended=len(choices) == 1)
                        if not repaired and repeated:
                            repaired = _confirmed_word(word, render_crop, lambda value: value == choices[0],
                                                       extended=True, repeated_phrase=True)
                    if repaired:
                        repaired = opening + (repaired.capitalize() if original[0].isupper() else repaired) + punctuation
                    elif (punctuation == "," and next_text == "со" and i + 2 < len(words)
                          and words[i + 2]["text"].casefold() in {"знаком", "зна-"}
                          and _comma_is_noise(word, render_crop)):
                        repaired = opening + original
                    elif (i == len(words) - 1 and not punctuation and following
                          and following[0]["text"][:1].islower() and _has_terminal_comma(word, cut, render_crop)):
                        repaired = opening + original + ","
                elif i == len(words) - 1 and following:
                    repaired = _confirmed_split_stem(word, following[0], render_crop, known)
                if repaired:
                    word["text"] = repaired
                    line["text"] = " ".join(value["text"] for value in words)
                    count += 1
    return count
