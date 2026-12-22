"""Separate the independent text flows on a wide scanned book spread."""

from __future__ import annotations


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


def spread_regions(lines: list[dict], width: int, height: int) -> list[list[dict]]:
    """Return the independent reading regions of a confirmed two-page spread."""
    cut = spread_gutter(lines, width, height)
    if cut is None:
        return []
    left = [line for line in lines if line["bbox"][2] <= cut]
    right = [line for line in lines if line["bbox"][0] >= cut]
    return _page_regions(left) + _page_regions(right)
