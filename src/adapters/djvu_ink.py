"""Recover printed details flattened by a DjVu hidden text layer."""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass

import cv2
import numpy as np

from src.adapters.djvu_letters import historical_endings

Box = tuple[int, int, int, int]
_FRACTION = re.compile(r"([0-9]+)([*?'‘’°\"]?)/([^/\s])([.,;:)]*)")
_BROKEN_PLUS = re.compile(r"[-−–—][\[f][-−–—]")


def _components(ink: np.ndarray) -> list[Box]:
    if not ink.size:
        return []
    _, _, stats, _ = cv2.connectedComponentsWithStats(ink)
    minimum = max(2, .008 * ink.shape[0] ** 2)
    return sorted((int(x), int(y), int(x + w), int(y + h)) for x, y, w, h, area in stats[1:]
                  if area >= minimum)


def _shape(ink: np.ndarray, box: Box) -> np.ndarray:
    x0, y0, x1, y1 = box
    glyph = ink[y0:y1, x0:x1]
    _, labels, stats, _ = cv2.connectedComponentsWithStats(glyph)
    primary = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return cv2.resize((labels == primary).astype(np.float32), (16, 24), interpolation=cv2.INTER_AREA)


def _slash(ink: np.ndarray, box: Box) -> bool:
    x0, y0, x1, y1 = box
    height, width = y1 - y0, x1 - x0
    if not (.68 * ink.shape[0] <= height and .18 * height <= width <= .62 * height):
        return False
    mask = ink[y0:y1, x0:x1]
    quarter = max(1, height // 4)
    upper = np.nonzero(mask[:quarter])[1]
    lower = np.nonzero(mask[-quarter:])[1]
    return bool(upper.size and lower.size and upper.mean() - lower.mean() >= .3 * width)


@dataclass(frozen=True)
class _Fraction:
    integer: str
    numerator: str
    denominator: str
    suffix: str
    raised: np.ndarray
    lowered: np.ndarray


def _fraction(ink: np.ndarray, text: str) -> _Fraction | None:
    match = _FRACTION.fullmatch(text)
    if not match:
        return None
    boxes = _components(ink)
    found = []
    for index in range(1, len(boxes) - 1):
        above, slash, below = boxes[index - 1:index + 2]
        height = slash[3] - slash[1]
        middle = (slash[1] + slash[3]) / 2
        if (_slash(ink, slash)
                and above[3] <= middle + .14 * height and below[1] >= middle - .10 * height
                and all(.29 * height <= box[3] - box[1] <= .74 * height for box in (above, below))
                and abs(above[2] - slash[0]) <= .30 * height and abs(below[0] - slash[2]) <= .50 * height):
            found.append((index, above, below))
    if len(found) != 1:
        return None
    index, above, below = found[0]
    digits, raised, denominator, suffix = match.groups()
    integer, numerator = (digits, raised) if raised else (digits[:-1], digits[-1])
    if bool(integer) != (index > 1):
        return None
    # OCR sometimes substitutes a comma for the lowered digit. A trailing
    # comma is retained only if there is separate print to its right.
    if suffix and index + 2 == len(boxes):
        return None
    return _Fraction(integer, numerator, denominator, suffix, _shape(ink, above), _shape(ink, below))


def _read_digit(shape: np.ndarray, examples: dict[str, list[np.ndarray]]) -> str:
    scores = sorted((min(float(np.mean(np.abs(shape - candidate))) for candidate in samples), digit)
                    for digit, samples in examples.items())
    if scores and scores[0][0] <= .23 and (len(scores) == 1 or scores[1][0] - scores[0][0] >= .04):
        return scores[0][1]
    return ""


def _ink_outline(shape: np.ndarray) -> np.ndarray | None:
    mask = (shape > .40).astype(np.uint8)
    points = cv2.findNonZero(mask)
    if points is None:
        return None
    cv2.fillConvexPoly(mask, cv2.convexHull(points), 1)
    # The upper outline survives when the counters fill with ink. Near
    # the baseline, bleed and serifs make the outline less distinctive.
    rows = mask[1:17]
    return np.stack((rows.argmax(axis=1), rows[:, ::-1].argmax(axis=1)), axis=1) / mask.shape[1]


def _filled_denominators(unread: dict[Box, _Fraction],
                         full_digits: dict[str, list[np.ndarray]]) -> dict[Box, str]:
    """Read a filled mark only when two printings support one digit."""
    if len(unread) < 2 or len(full_digits) < 2:
        return {}
    outlines = {
        digit: [ol for shape in samples if (ol := _ink_outline(shape)) is not None]
        for digit, samples in full_digits.items()
    }
    outlines = {digit: samples for digit, samples in outlines.items() if samples}
    if len(outlines) < 2:
        return {}
    comparisons = {}
    for box, fraction in unread.items():
        if not fraction.numerator.isdecimal() or fraction.lowered.mean() < .62:
            continue
        outline = _ink_outline(fraction.lowered)
        if outline is None:
            continue
        comparisons[box] = {
            digit: min(float(np.mean(np.abs(outline - sample))) for sample in samples)
            for digit, samples in outlines.items()
        }
    votes = defaultdict(set)
    for box, scores in comparisons.items():
        (first, digit), (second, _) = sorted((cost, digit) for digit, cost in scores.items())[:2]
        if first > .07 or second - first < .02:
            continue
        for peer, other in comparisons.items():
            if peer == box or unread[peer].numerator != unread[box].numerator:
                continue
            if (other[digit] <= .075 and other[digit] <= min(other.values()) + .012
                    and np.mean(np.abs(unread[box].lowered - unread[peer].lowered)) <= .15):
                votes[box].add(digit)
                votes[peer].add(digit)
    return {box: next(iter(digits)) for box, digits in votes.items() if len(digits) == 1}


def _cross(ink: np.ndarray, box: Box) -> bool:
    x0, y0, x1, y1 = box
    height, width = y1 - y0, x1 - x0
    if not (.65 * width <= height <= 1.55 * width and height >= .55 * ink.shape[0]):
        return False
    glyph = ink[y0:y1, x0:x1]
    horizontal = glyph[height // 3:2 * height // 3 + 1].sum(axis=1)
    vertical = glyph[:, width // 3:2 * width // 3 + 1].sum(axis=0)
    return bool(glyph.mean() < .55 and horizontal.max() >= .77 * width and vertical.max() >= .77 * height)


class DjvuInk:
    def __init__(self, gray: np.ndarray, width: int, height: int):
        self.ink = cv2.adaptiveThreshold(gray, 1, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                         cv2.THRESH_BINARY_INV, 31, 13)
        self.x_scale = gray.shape[1] / width
        self.y_scale = gray.shape[0] / height
        self.height = height

    def _crop(self, box: Box) -> np.ndarray:
        left, bottom, right, top = box
        h, w = self.ink.shape
        x0, x1 = max(0, round(left * self.x_scale)), min(w, round(right * self.x_scale))
        y0 = max(0, round((self.height - top) * self.y_scale))
        y1 = min(h, round((self.height - bottom) * self.y_scale))
        return self.ink[y0:y1, x0:x1]

    def _padded_crop(self, box: Box) -> np.ndarray:
        left, bottom, right, top = box
        pad = round((top - bottom) * .10)
        return self._crop((left, bottom - pad, right, top + pad))

    def wrap_split(self, text: str, upper: Box, lower: Box) -> int | None:
        """Locate a printed hyphen and estimate the break from both ink spans."""
        pad = (upper[3] - upper[1]) // 2
        upper_ink = self._crop((upper[0], upper[1] - pad // 2, upper[2] + pad * 2, upper[3] + pad // 2))
        lower_ink = self._crop((lower[0], lower[1] - pad // 2, lower[2], lower[3] + pad // 2))
        if not upper_ink.size or not lower_ink.size:
            return None
        body = (upper[3] - upper[1]) * self.y_scale
        tall = cv2.morphologyEx(upper_ink, cv2.MORPH_OPEN, np.ones((max(2, round(.50 * body)), 1), np.uint8),
                               borderType=cv2.BORDER_CONSTANT, borderValue=0)
        letters = _components(tall)
        lower_boxes = _components(lower_ink)
        if not letters or not lower_boxes:
            return None
        end = max(box[2] for box in letters)
        dashes = [_components(upper_ink), _components(upper_ink & (1 - tall))]
        rightmost = [max(boxes, key=lambda box: box[2]) for boxes in dashes if boxes]
        if not any(x0 >= end - .15 * body and .20 * body <= x1 - x0 <= .85 * body
                   and y1 - y0 <= .45 * body and x1 - x0 >= 1.45 * (y1 - y0)
                   for x0, y0, x1, y1 in rightmost):
            return None
        # The combined word's original right edge belongs to the upper
        # fragment. The neighboring spaces delimit the two printed runs.
        prefix = upper[2] - upper[0]
        suffix = lower[2] - lower[0]
        position = len(text) * prefix / (prefix + suffix)
        split = round(position)
        if 1 < split < len(text) - 1 and abs(position - split) <= .4:
            return split
        return None

    def math_text(self, words: list[tuple[str, Box]]) -> dict[Box, str]:
        """Use print geometry and same-page digit examples for ambiguous math."""
        fractions = {}
        examples = defaultdict(list)
        integers = []
        repaired = {}
        for text, box in words:
            if _FRACTION.fullmatch(text):
                if fraction := _fraction(self._padded_crop(box), text):
                    fractions[box] = fraction
                    for digit, shape in ((fraction.numerator, fraction.raised), (fraction.denominator, fraction.lowered)):
                        if digit in "0123456789":
                            examples[digit].append(shape)
            elif _BROKEN_PLUS.search(text):
                region = self._crop(box)
                if _BROKEN_PLUS.subn("", text)[1] == 1 and sum(_cross(region, glyph) for glyph in _components(region)) == 1:
                    repaired[box] = _BROKEN_PLUS.sub(" + ", text).strip()
            elif re.fullmatch(r"[0-9]{1,4}[.,]?", text):
                region = self._crop(box)
                body = text.rstrip(".,")
                integers.append((body, box))
                glyphs = [glyph for glyph in _components(region) if glyph[3] - glyph[1] >= .68 * region.shape[0]]
                if len(glyphs) == len(body):
                    for digit, glyph in zip(body, glyphs, strict=True):
                        examples[digit].append(_shape(region, glyph))
        denominators = {
            box: fraction.denominator if fraction.denominator.isdecimal() else _read_digit(fraction.lowered, examples)
            for box, fraction in fractions.items()
        }
        unread = {box: fraction for box, fraction in fractions.items() if not denominators[box]}
        if len(unread) >= 2:
            full_digits = defaultdict(list)
            for body, box in integers:
                region = self._padded_crop(box)
                components = _components(region)
                height = max((y1 - y0 for _, y0, _, y1 in components), default=0)
                glyphs = [glyph for glyph in components if glyph[3] - glyph[1] >= .85 * height]
                if len(glyphs) == len(body):
                    for digit, glyph in zip(body, glyphs, strict=True):
                        full_digits[digit].append(_shape(region, glyph))
            denominators.update(_filled_denominators(unread, full_digits))
        for box, fraction in fractions.items():
            numerator = fraction.numerator if fraction.numerator.isdecimal() else _read_digit(fraction.raised, examples)
            denominator = denominators[box]
            if numerator and denominator:
                integer = f"{fraction.integer} " if fraction.integer else ""
                repaired[box] = f"{integer}{numerator}/{denominator}{fraction.suffix}"
        return repaired

    def read_words(self, words: list[tuple[str, Box]]) -> dict[Box, str]:
        return {**self.math_text(words), **historical_endings(words, self._crop)}
