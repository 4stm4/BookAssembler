"""Reread numbered footnotes below a short printed separator."""

import re
from difflib import SequenceMatcher

import cv2
import numpy as np

from src.corpus.local_ocr import read_crop, russian_dictionary
from src.corpus.numeric_vision import _submit
from src.corpus.ocr_layout import flatten_scan_light
from src.corpus.text import edit_distance


_OCR_MARKER = re.compile(r'''^\s*[1-9¹²³⁴⁵⁶⁷⁸⁹*"'?!]{1,2}\)\s''')
_NOTE = re.compile(r"[1-9]\) [А-Яа-яЁё0-9 ,.:;()+–—-]{18,500}[.!?,]")
_MARKER = re.compile(r"(?<!\S)([1-9])\)\s+")


def positioned_marker(value, source_words):
    """Keep the measured first-token position of a recovered note marker."""
    if not source_words or not _OCR_MARKER.match(source_words[0]["text"] + " "):
        return None
    return {**source_words[0], "text": value.split(maxsplit=1)[0]}


def footnote_groups(lines):
    """Split when successive entries start at the same measured indentation."""
    groups = []
    indent = None
    for line in sorted(lines, key=lambda row: row["box"].y0):
        x = line["box"].x0
        if _OCR_MARKER.match(line["text"]) and (indent is None or abs(x - indent) <= .012):
            indent = x if indent is None else indent
            groups.append([])
        if groups:
            groups[-1].append(line)
    return groups if len(groups) >= 2 else []


def has_footnote_rule(gray):
    """A short thin rule at the left separates notes from body text."""
    height, width = gray.shape
    if height < 12 or width < 150:
        return False
    _, ink = cv2.threshold(gray, 0, 1, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    ink = ink[:, :round(.45 * width)]
    lines = cv2.HoughLinesP(ink, 1, np.pi / 180, threshold=max(10, round(.026 * width)),
                           minLineLength=.055 * width, maxLineGap=.018 * width)
    return lines is not None and any(abs(y1 - y0) <= .13 * abs(x1 - x0) and min(x0, x1) < .19 * width
                                     for x0, y0, x1, y1 in lines.reshape(-1, 4))


def is_rule_only(gray):
    """Confirm that a small OCR box contains a ruling stroke and no print."""
    height, width = gray.shape
    if height < 12 or width < 4 * height:
        return False
    _, ink = cv2.threshold(gray, 0, 1, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    trace = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, np.ones((1, max(3, round(.018 * width))), np.uint8))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(trace)
    for index, (_, _, span, rise, _) in enumerate(stats[1:], 1):
        if span < .70 * width or rise > .35 * height:
            continue
        on_rule = int(ink[labels == index].sum())
        if on_rule >= .91 * ink.sum():
            return True
    return False


def _read(provider, image, number):
    scale = min(1, 1550 / max(image.shape))
    image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    padded = cv2.copyMakeBorder(image, 12, 12, 12, 12, cv2.BORDER_CONSTANT, value=255)
    text = " ".join((_submit(provider, padded, "Text Recognition:", 180) or "").split())
    markers = list(_MARKER.finditer(text))
    for index, mark in enumerate(markers):
        if int(mark[1]) == number:
            end = markers[index + 1].start() if index + 1 < len(markers) else len(text)
            value = text[mark.start():end].strip()
            return value if _NOTE.fullmatch(value) else ""
    return ""


def _agree_note(first, second):
    if not first or not second or re.findall(r"\d+", first) != re.findall(r"\d+", second):
        return None
    if edit_distance(first, second) > .18 * len(first):
        return None
    if first == second:
        return first
    with russian_dictionary() as known:
        if known is None:
            return None

        def errors(text):
            return sum(not known(word.casefold()) for word in re.findall(r"[А-Яа-яЁё]{4,}", text))

        a, b = errors(first), errors(second)
    return first if a < b else second if b < a else None


def read_footnote(gray, provider, number):
    """Require agreement on the measured note and its printed numbers."""
    flat = flatten_scan_light(gray)
    first, second = (_read(provider, image, number) for image in (gray, flat))
    if value := _agree_note(first, second):
        return value
    if not (first or second):
        return None
    # Faded strokes can disappear in one OCR view. A third view can
    # confirm a reading, but the printed numbers still need two votes.
    sharper = cv2.addWeighted(flat, 1.55, cv2.GaussianBlur(flat, (0, 0), 1.2), -.55, 0)
    third = _read(provider, sharper, number)
    supported = {value for prior in (first, second) if (value := _agree_note(prior, third))}
    return next(iter(supported)) if len(supported) == 1 else None


def _core(text):
    return re.sub(r"[^а-яё0-9-]", "", text.casefold())


def _reduce_tile(tile):
    # Area sampling suppresses isolated stains in a high-resolution crop.
    return cv2.resize(tile, None, fx=.68, fy=.68, interpolation=cv2.INTER_AREA)


def _word_readings(tile):
    if tile is None or not tile.size:
        return []
    plain = read_crop(tile, mode=7, language="rus")
    flat = flatten_scan_light(tile)
    contrast = cv2.addWeighted(flat, 1.65, cv2.GaussianBlur(flat, (0, 0), 1), -.65, 0)
    readings = [plain, read_crop(flat, mode=7, language="rus"),
                read_crop(flat, mode=8, language="rus"), read_crop(contrast, mode=8, language="rus")]
    if min(tile.shape) >= 48:
        reduced = _reduce_tile(tile)
        readings += [read_crop(reduced, mode=7, language="rus"),
                     read_crop(flatten_scan_light(reduced), mode=7, language="rus")]
    return readings


def _matching_letters(tile):
    """Confirm two similar italic glyphs, leaving the trailing point out."""
    if min(tile.shape) < 12:
        return False
    threshold, _ = cv2.threshold(tile, 0, 1, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    matches = 0
    for contrast in (.94, 1, 1.07):
        ink = (tile < threshold * contrast).astype(np.uint8)
        _, _, stats, _ = cv2.connectedComponentsWithStats(ink)
        glyphs = [tuple(map(int, item)) for item in stats[1:] if item[4] >= 8]
        if len(glyphs) < 3:
            continue
        height = max(glyph[3] for glyph in glyphs)
        point = max(glyphs, key=lambda glyph: glyph[0])
        if point[2] > .50 * height or point[3] > .60 * height:
            continue
        x0, x1 = min(g[0] for g in glyphs), point[0]
        y0, y1 = min(g[1] for g in glyphs), max(g[1] + g[3] for g in glyphs if g != point)
        width = x1 - x0
        if not 2 * height <= width <= 3.6 * height:
            continue
        glyphs_ink = ink[y0:y1, x0:x1]
        projection = glyphs_ink.sum(axis=0)
        split = min(range(round(.42 * width), round(.58 * width) + 1),
                    key=lambda x: (projection[x], abs(x - width / 2)))
        if projection[split] > .17 * height:
            continue
        shapes = []
        for part in (glyphs_ink[:, :split], glyphs_ink[:, split:]):
            yy, xx = np.nonzero(part)
            if len(xx) < height:
                break
            tight = part[min(yy):max(yy) + 1, min(xx):max(xx) + 1]
            shapes.append(cv2.resize(tight.astype(np.float32), (24, 24), interpolation=cv2.INTER_AREA))
        if len(shapes) != 2 or np.abs(shapes[0] - shapes[1]).mean() > .37:
            continue
        first, second = (cv2.GaussianBlur(shape, (5, 5), .9) for shape in shapes)
        # Compensate for the slight vertical and horizontal drift of
        # broken italic strokes inside their measured character bounds.
        distance = min(np.abs(first - cv2.warpAffine(
            second, np.float32([[1, 0, dx], [0, 1, dy]]), (24, 24))).mean()
            for dx in range(-2, 3) for dy in range(-2, 3))
        if distance <= .21:
            matches += 1
    return matches >= 2


def _refine_word(current, source, index, crop_word, terms, units, known, *, after_number=False):
    before, native = _core(current), _core(source["text"])
    if before == native or not before.isalpha():
        return current
    tile = crop_word(source, index)
    if tile is None or not tile.size:
        return current
    if after_number and len(before) == 2:
        expected = before[0] * 2
        if (expected in units and before != expected
                and (_matching_letters(tile) or min(tile.shape) >= 48 and _matching_letters(_reduce_tile(tile)))):
            return current[:1] + current[0].casefold() + current[2:]
    elif 3 <= len(native) and native.isalpha():
        readings = [(_core(text), confidence) for text, confidence in _word_readings(tile)]
        votes = sum(text == native and score >= 52 for text, score in readings)
        if (edit_distance(before, native) <= 3 and votes >= (1 if native in known else 2)
                and (before not in known or native in known)):
            match = native
        else:
            supported = [term for term in terms if before not in known and 5 <= len(term)
                         and 0 < edit_distance(term, before) <= 2
                         and edit_distance(term, native) <= 1 and any(
                             text and score >= 40 and edit_distance(term, text) <= 1 for text, score in readings)]
            if len(supported) != 1:
                return current
            match, = supported
        suffix = current[len(current.rstrip(".,;:!?")):]
        return (match.capitalize() if current[:1].isupper() else match) + suffix
    return current


def refine_note_words(text, words, crop_word, table_text):
    """Resolve word disagreements using their own scan areas and verified table vocabulary."""
    tokens = text.split()
    terms = set(re.findall(r"[а-яё]{5,}", table_text.casefold()))
    units = set(re.findall(r"\([а-яё]\s+([а-яё]{2})\.\)", table_text.casefold()))
    current, native = [_core(word) for word in tokens], [_core(word["text"]) for word in words]
    with russian_dictionary() as valid:
        known = {word for word in native + current if valid and word.isalpha() and valid(word)}
    alignment = SequenceMatcher(None, current, native, autojunk=False)
    for tag, left, right, start, stop in reversed(alignment.get_opcodes()):
        if tag != "replace" or not 0 < right - left <= 4:
            continue
        if right - left == stop - start:
            for i, j in zip(range(left, right), range(start, stop), strict=True):
                after_number = i > 0 and current[i - 1].isdecimal()
                tokens[i] = _refine_word(tokens[i], words[j], j, crop_word, terms, units, known,
                                         after_number=after_number)
        elif stop - start == right - left + 1:
            # Locate an omitted word only inside a short span bounded by
            # matching words. Both adjacent optical words must be legible.
            if left == 0 or right == len(current):
                continue
            ranked = []
            for offset in range(right - left):
                i, j = left + offset, start + offset
                pairs = list(zip(current[left:right], native[start:j + 1] + native[j + 2:stop], strict=True))
                ranked.append((sum(edit_distance(a, b) for a, b in pairs), i, j))
            ranked.sort()
            cost, i, j = ranked[0]
            if (len(ranked) > 1 and ranked[1][0] - cost < 2 or edit_distance(current[i], native[j]) > 1
                    or not (native[j].isalpha() and native[j + 1].isalpha())):
                continue
            observations = [_word_readings(crop_word(words[k], k)) for k in (j, j + 1)]
            if all(any(_core(token) == native[k] and score >= 52 for token, score in readings)
                   for k, readings in zip((j, j + 1), observations, strict=True)):
                for idx, word in zip(range(left, right), [n for n in range(start, stop) if n != j + 1], strict=True):
                    if idx != i:
                        tokens[idx] = _refine_word(tokens[idx], words[word], word, crop_word, terms, units, known)
                suffix = tokens[i][len(tokens[i].rstrip(".,;:!?")):]
                tokens[i:i + 1] = [native[j], native[j + 1] + suffix]
    return " ".join(tokens)
