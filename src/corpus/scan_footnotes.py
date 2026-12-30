"""Reread numbered footnotes below a short printed separator."""

import re

import cv2
import numpy as np

from src.corpus.local_ocr import russian_dictionary
from src.corpus.numeric_vision import _submit
from src.corpus.ocr_layout import flatten_scan_light
from src.corpus.text import edit_distance


_OCR_MARKER = re.compile(r'''^\s*[1-9¹²³⁴⁵⁶⁷⁸⁹*"'?!]{1,2}\)\s''')
_NOTE = re.compile(r"[1-9]\) [А-Яа-яЁё0-9 ,.:;()+–—-]{18,500}[.!?,]")
_MARKER = re.compile(r"(?<!\S)([1-9])\)\s+")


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


def read_footnote(gray, provider, number):
    """Require agreement on the measured note and its printed numbers."""
    first, second = (_read(provider, image, number) for image in (gray, flatten_scan_light(gray)))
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
