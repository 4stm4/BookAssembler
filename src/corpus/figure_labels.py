"""Read positioned text in embedded diagrams with nearby printed label definitions."""

from __future__ import annotations

import re
from statistics import median

import cv2
import numpy as np

from src.corpus.math_ocr import Line
from src.corpus.text import edit_distance


_LABEL_DEFINITION = re.compile(r"^([^\W\d_][\w -]{0,35})\s+\(([A-Z][A-Z0-9_-]{1,23})\):")
_CODE_LOOKALIKES = str.maketrans("OI", "01")


def diagram_label_mask(gray: np.ndarray) -> np.ndarray | None:
    """Remove large sparse contours and long rules from a light diagram."""
    if np.count_nonzero(gray >= 185) < .55 * gray.size:
        return None
    _, labels, stats, _ = cv2.connectedComponentsWithStats((gray < 145).astype(np.uint8), connectivity=8)
    _, _, widths, heights, areas = stats.T
    size = min(gray.shape)
    letters = ((heights >= max(6, .009 * size)) & (heights <= .075 * size)
               & (widths >= .13 * heights) & (widths <= 2 * heights) & (areas >= 10))
    letters[0] = False
    if np.count_nonzero(letters) < 12:
        return None
    height = float(np.median(heights[letters]))
    large = (widths > 4 * height) | (heights > 2.5 * height)
    stroke = large & ((areas < .28 * widths * heights) | (np.minimum(widths, heights) < .2 * height))
    stroke[0] = False
    network = stroke & (widths > 5 * height) & (heights > 3 * height)
    if not np.any(network) and np.count_nonzero(stroke) < 2:
        return None
    keep = ~stroke
    keep[0] = False
    return np.where(keep[labels], gray, 255).astype(np.uint8)


def nearby_label_definitions(lines: list[dict], image: tuple[int, ...]) -> dict[str, str]:
    """Read unambiguous definitions immediately above or below the illustration."""
    definitions: dict[str, set[str]] = {}
    for line in lines:
        x0, y0, x1, y1 = line["bbox"]
        if min(x1, image[2]) <= max(x0, image[0]):
            continue
        distance = max(image[1] - y1, y0 - image[3])
        if 0 <= distance <= 170_000 and (match := _LABEL_DEFINITION.match(line["text"])):
            name, code = match.groups()
            definitions.setdefault(name, set()).add(code)
    return {name: next(iter(codes)) for name, codes in definitions.items() if len(codes) == 1}


def positioned_labels(line: Line, definitions: dict[str, str]):
    """Resolve visibly anchored codes and split labels that touch in the raster."""
    if not line.glyphs or median(glyph.confidence for glyph in line.glyphs) < 85:
        return []
    original = [(line.text, line.box)]
    starts = sorted((match.start(), match.end(), name) for name in definitions
                    for match in re.finditer(re.escape(name) + r"\s+\(", line.text))
    if len(starts) < 2 or starts[0][0] != 0:
        return original
    resolved, complete = [], False
    for index, (left, opening, name) in enumerate(starts):
        right = starts[index + 1][0] if index + 1 < len(starts) else len(line.text)
        observed = line.text[opening:right].rstrip()
        expected = definitions[name]
        folded = expected.translate(_CODE_LOOKALIKES)
        observed_code = observed.removesuffix(")").translate(_CODE_LOOKALIKES)
        if observed.endswith(")") and observed_code == folded:
            complete |= observed == expected + ")"
        elif (index + 1 == len(starts) or line.text[right - 1].isspace()
              or not re.fullmatch(r"[A-Z][A-Z0-9_-]{1,23}", observed)
              or observed_code[:2] != folded[:2]
              or edit_distance(folded[:len(observed_code)], observed_code) > 1):
            return original
        boxes = [glyph.box for glyph in line.glyphs if left <= glyph.at < right]
        if not boxes:
            return original
        x0, y0, x1, y1 = zip(*boxes, strict=True)
        resolved.append((f"{name} ({expected})", (min(x0), min(y0), max(x1), max(y1))))
    return resolved if complete else original
