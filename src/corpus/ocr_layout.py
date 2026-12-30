"""Separate the independent text flows on a wide scanned book spread."""

from __future__ import annotations

import numpy as np
import cv2


def flatten_scan_light(gray):
    """Remove paper shading while retaining dark strokes and their coordinates."""
    size = max(9, round(.025 * gray.shape[1])) | 1
    background = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, np.ones((size, size), np.uint8))
    return cv2.divide(gray, np.maximum(background, 1), scale=255)


def scan_text_angle(gray):
    """Estimate the angle from aligned ink rather than already segmented OCR lines."""
    height, width = gray.shape
    # Leave out the edges, where the dark binding and scanner border can
    # outweigh the printed lines. Work at a bounded resolution.
    core = gray[height // 5:4 * height // 5, width // 8:7 * width // 8]
    if min(core.shape) < 50:
        return 0.0
    scale = min(1, 850 / max(core.shape))
    core = cv2.resize(core, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    ink = (core < 170).astype(np.uint8)
    if ink.mean() < .01:
        return 0.0
    center = (ink.shape[1] / 2, ink.shape[0] / 2)

    def sharpness(angle):
        matrix = cv2.getRotationMatrix2D(center, angle, 1)
        aligned = cv2.warpAffine(ink, matrix, ink.shape[::-1], flags=cv2.INTER_NEAREST)
        projection = aligned.sum(axis=1, dtype=np.float32)
        return float(np.square(np.diff(projection)).sum())

    coarse = max(np.arange(-5, 5.1, .5), key=sharpness)
    angle = max(np.arange(coarse - .4, coarse + .41, .1), key=sharpness)
    return float(angle) if .45 <= abs(angle) <= 5 and sharpness(angle) > 1.18 * sharpness(0) else 0.0


def _gutter(lines: list[dict], low: float, high: float, width: int) -> float | None:
    """Find a continuous gap between two dense groups of printed lines."""
    right_edge = 0
    gaps = []
    for left, _, right, _ in sorted(line["bbox"] for line in lines):
        if left - right_edge >= width and low <= (left + right_edge) / 2 <= high:
            gaps.append((left - right_edge, (left + right_edge) / 2))
        right_edge = max(right_edge, right)
    for _, cut in sorted(gaps, reverse=True):
        left = [line["bbox"] for line in lines if line["bbox"][2] <= cut]
        right = [line["bbox"] for line in lines if line["bbox"][0] >= cut]
        if len(left) >= 8 and len(right) >= 8:
            top = max(min(box[1] for box in side) for side in (left, right))
            bottom = min(max(box[3] for box in side) for side in (left, right))
            if bottom - top >= 300:
                return cut
    return None


def _page_regions(lines: list[dict]) -> list[list[dict]]:
    """Keep a page-wide title and footer around its own internal columns."""
    if not lines:
        return []
    body = [line for line in lines if len(line["text"]) >= 10 and
            line["bbox"][2] - line["bbox"][0] >= 55]
    if len(body) < 16:
        return [lines]
    core = [line for line in body if 155 <= line["bbox"][1] <= 855]
    x0 = min(line["bbox"][0] for line in body)
    x1 = max(line["bbox"][2] for line in body)
    cut = _gutter(core, x0 + (x1 - x0) * 0.30, x0 + (x1 - x0) * 0.70, 12)
    if cut is None:
        return [lines]

    # Headings may straddle a gutter above both columns. A bridge in the
    # body is ambiguous, so leave that page to the normal layout analyzers.
    top = min(line["bbox"][1] for line in core)
    bottom = max(line["bbox"][3] for line in body)
    header, left, right, footer = [], [], [], []
    for line in lines:
        x0, y0, x1, y1 = line["bbox"]
        if y1 <= top:
            header.append(line)
        elif y0 >= bottom:
            footer.append(line)
        elif x1 <= cut:
            left.append(line)
        elif x0 >= cut:
            right.append(line)
        else:
            return [lines]
    return [region for region in (header, left, right, footer) if region]


def spread_gutter(lines: list[dict], width: int, height: int) -> float | None:
    """Locate the binding when a landscape scan has a clear centre gutter.

    Tesseract boxes use a 0–1000 coordinate grid. A few marks in the binding
    may be present, but a printed line through the binding makes the split
    unsafe. Each side needs sustained text, rather than just marginal notes.
    """
    if width < 1.2 * height:
        return None
    body = [line for line in lines if len(line["text"]) >= 15 and
            line["bbox"][2] - line["bbox"][0] >= 100]
    cut = _gutter(body, 410, 590, 36)
    if cut is None:
        return None
    crossings = [line for line in lines if line["bbox"][0] < cut < line["bbox"][2]]
    # An isolated mark touching the top or bottom of the binding is scan
    # debris. A crossing inside the page or a multi-character span is real
    # layout evidence and must prevent the split.
    if any(len(line["text"].strip()) != 1 or not (
        (line["bbox"][1] <= 12 and line["bbox"][3] <= 45)
        or (line["bbox"][1] >= 955 and line["bbox"][3] >= 988)
    ) for line in crossings):
        return None
    return cut


def shadowed_binding(lines: list[dict], gray) -> tuple[int, list[dict]] | None:
    """Recover a physical binding obscured by OCR lines that join facing pages."""
    height, width = gray.shape
    if width < 1.2 * height or height < 100:
        return None
    first, last = round(.46 * width), round(.54 * width)
    interior = gray[height // 10:height - height // 10]
    profile = np.median(interior[:, first:last], axis=0)
    darkest = int(np.argmin(profile))
    spine = first + darkest
    reach, margin = round(.06 * width), round(.033 * width)
    left = np.median(interior[:, spine - reach:spine - margin])
    right = np.median(interior[:, spine + margin:spine + reach])
    # A thin grid rule can be dark too. Require a broad shadow with a
    # brighter paper shoulder on each side, maintained down the scan.
    if min(left, right) - profile[darkest] < 35 or profile[darkest] > 165:
        return None
    shadow = profile < min(left, right) - 25
    edges = np.flatnonzero(np.diff(np.r_[False, shadow, False]))
    if not any(a <= darkest < b and .006 * width <= b - a <= .075 * width
               for a, b in zip(edges[::2], edges[1::2], strict=True)):
        return None
    if sum(np.median(band[:, spine]) < min(left, right) - 22
           for band in np.array_split(interior, 8)) < 6:
        return None

    cut = round(1000 * spine / width)
    split = []
    for line in lines:
        x0, _, x1, _ = line["bbox"]
        if not x0 < cut < x1:
            split.append(line)
            continue
        words = line.get("source_words", [])
        if not words or any(w["bbox"][0] < cut < w["bbox"][2] and len(w["text"]) > 1 for w in words):
            return None
        for side in ([w for w in words if w["bbox"][2] <= cut],
                     [w for w in words if w["bbox"][0] >= cut]):
            if side:
                boxes = [w["bbox"] for w in side]
                x0, y0 = map(min, zip(*(box[:2] for box in boxes), strict=True))
                x1, y1 = map(max, zip(*(box[2:] for box in boxes), strict=True))
                split.append({**line, "bbox": [x0, y0, x1, y1],
                              "text": " ".join(w["text"] for w in side), "source_words": side})
    # Text must actually occupy both facing pages over a sustained height.
    body = [line["bbox"] for line in split if len(line["text"]) >= 15
            and line["bbox"][2] - line["bbox"][0] >= 100]
    sides = ([b for b in body if b[2] <= cut], [b for b in body if b[0] >= cut])
    if any(len(side) < 8 for side in sides):
        return None
    if min(max(b[3] for b in side) for side in sides) - max(min(b[1] for b in side) for side in sides) < 300:
        return None
    return cut, split


def spread_regions(lines: list[dict], width: int, height: int, *, binding: float | None = None) -> list[list[dict]]:
    """Return the independent reading regions of a confirmed two-page spread."""
    cut = binding if binding is not None else spread_gutter(lines, width, height)
    if cut is None:
        return []
    left = [line for line in lines if line["bbox"][2] <= cut]
    right = [line for line in lines if line["bbox"][0] >= cut]
    return _page_regions(left) + _page_regions(right)
