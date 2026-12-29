"""ocr: Pure decision logic — no KRM writes, no I/O."""

from src.analyzers.ocr.signals import FAILURE_BUDGET_RATIO, MIN_FAILURE_BUDGET, _FONT_FAMILIES, log
import json
import logging
import re
from typing import Any, Dict, List, Optional, Tuple
from src.krm.models import (
    ContainerUnit,
    KnowledgeDocument,
    NormalizedRect,
    StyleDescriptor,
    StyledTextSpan,
    TextLineInline,
    VisualLayout,
)

_OCR_TEXT_FIELD = re.compile(r'\{\s*"text"\s*:\s*')
_OCR_BBOX_FIELD = re.compile(r'\s*,\s*"bbox"\s*:\s*\[')
_JSON_DECODER = json.JSONDecoder()
_NO_TEXT_RESPONSE = re.compile(
    r"\s*(?:(?:страница|изображение)(?:\s+кажется)?\s+пуст(?:ая|ой|ое|ым)"
    r"\s*[,.;—–-]?\s*)?(?:нет читаемого текста|читаемый текст отсутствует)\.?\s*"
    r"|\s*(?:(?:the )?(?:page|image) (?:is|appears) (?:blank|empty)\s*[.,;:—–-]?\s*)?"
    r"(?:no (?:readable|legible|visible) text(?: (?:is )?(?:present|found|detected))?)\.?\s*",
    re.I,
)


def is_ocr_no_text_response(text: str) -> bool:
    """Distinguish a model's empty-result message from transcribed text."""
    return _NO_TEXT_RESPONSE.fullmatch(text) is not None


def recover_truncated_ocr_text(record: str) -> Optional[str]:
    """Recover a complete text field from an OCR record cut off in its metadata."""
    record = record.strip()
    prefix = _OCR_TEXT_FIELD.match(record)
    if prefix is None:
        return None
    try:
        text, end = _JSON_DECODER.raw_decode(record, prefix.end())
    except json.JSONDecodeError:
        return None
    if not isinstance(text, str) or not _OCR_BBOX_FIELD.match(record, end):
        return None
    try:
        _JSON_DECODER.raw_decode(record)
    except json.JSONDecodeError as exc:
        if exc.pos == len(record) or (exc.pos > end and exc.msg == "Unterminated string starting at"):
            return text.strip()
    return None


def _clamp(v: float) -> float:
    return 0.0 if v < 0.0 else (1.0 if v > 1.0 else v)

def _rect_from(
    raw: Any,
    page_box: NormalizedRect,
    scale: Tuple[float, float] = (1000.0, 1000.0),
) -> Optional[NormalizedRect]:
    """Map a model bbox (0-1000 or image pixels) into the page's own box.

    RFC 0002 §inv3 requires [0,1] with x0<=x1, so a box the model reports
    inverted or past the edge is repaired here rather than propagated into
    the KRM (where the NormalizedRect constructor would reject it outright).
    """
    if not isinstance(raw, (list, tuple)) or len(raw) != 4:
        return None
    sx, sy = max(1.0, float(scale[0])), max(1.0, float(scale[1]))
    try:
        x0 = float(raw[0]) / sx
        y0 = float(raw[1]) / sy
        x1 = float(raw[2]) / sx
        y1 = float(raw[3]) / sy
    except (TypeError, ValueError):
        return None
    if not all(v == v and abs(v) != float("inf") for v in (x0, y0, x1, y1)):
        return None
    if x1 < x0:
        x0, x1 = x1, x0
    if y1 < y0:
        y0, y1 = y1, y0
    w = page_box.x1 - page_box.x0
    h = page_box.y1 - page_box.y0
    return NormalizedRect(
        _clamp(page_box.x0 + x0 * w), _clamp(page_box.y0 + y0 * h),
        _clamp(page_box.x0 + x1 * w), _clamp(page_box.y0 + y1 * h),
    )

def _style_from(obj: Dict[str, Any]) -> Optional[StyleDescriptor]:
    family = _FONT_FAMILIES.get(str(obj.get("font") or "").strip().lower())
    bold = bool(obj.get("bold"))
    if family is None and not bold:
        return None                       # nothing observed worth recording
    return StyleDescriptor(
        font_family=family or "sans-serif",
        is_bold=bold,
        is_monospace=(family == "monospace"),
    )

def _parse_ocr(
    text: str,
    page_box: NormalizedRect,
    image_size: Optional[Tuple[int, int]] = None,
) -> List[Tuple[str, Optional[NormalizedRect], Optional[StyleDescriptor]]]:
    """Read the model's per-line JSON, tolerating a plain-text answer.

    Asking for geometry does not guarantee getting it. When the model replies
    with bare lines the page still transcribes — those lines just fall back to
    sharing the page box, which is what every line did before geometry was
    requested at all.

    OpenAI vision models (e.g. GLM-VL) frequently emit raw pixel coordinates
    ``[0..img_w, 0..img_h]`` instead of normalized ``0..1000``. When
    ``image_size`` is supplied and coordinates exceed 1005 (or pixel scale is
    implied by ``image_size``), normalize by ``(img_w, img_h)`` so boxes never
    shift or clamp to ``1.0``.
    """
    out: List[Tuple[str, Optional[NormalizedRect], Optional[StyleDescriptor]]] = []
    body = text.strip()
    if body.startswith("```"):
        body = re.sub(r"^```[^\n]*\n?", "", body)
        body = re.sub(r"\n?```\s*$", "", body)

    rows: Optional[List[Any]] = None
    if body.lstrip().startswith("["):
        try:
            parsed = json.loads(body)
            rows = parsed if isinstance(parsed, list) else None
        except ValueError:
            pass
    if rows is None:
        rows = []
        for raw in body.splitlines():
            raw = raw.strip().rstrip(",")
            if not raw:
                continue
            if raw.startswith("{"):
                try:
                    rows.append(json.loads(raw))
                    continue
                except json.JSONDecodeError:
                    if _OCR_TEXT_FIELD.match(raw):
                        recovered = recover_truncated_ocr_text(raw)
                        if recovered:
                            rows.append(recovered)
                        continue
            rows.append(raw)

    scale: Tuple[float, float] = (1000.0, 1000.0)
    if image_size and image_size[0] > 0 and image_size[1] > 0:
        valid_bboxes = 0
        exceeding = 0
        for row in rows:
            if isinstance(row, dict) and isinstance(row.get("bbox"), (list, tuple)) and len(row["bbox"]) == 4:
                try:
                    mx = max(float(row["bbox"][0]), float(row["bbox"][2]))
                    my = max(float(row["bbox"][1]), float(row["bbox"][3]))
                except (TypeError, ValueError):
                    continue
                valid_bboxes += 1
                if mx > 1005.0 or my > 1005.0:
                    exceeding += 1
        if valid_bboxes > 0 and exceeding * 2 >= valid_bboxes:
            scale = (float(image_size[0]), float(image_size[1]))

    for row in rows:
        if isinstance(row, dict):
            line = str(row.get("text") or "").strip()
            if line and not is_ocr_no_text_response(line):
                out.append((line, _rect_from(row.get("bbox"), page_box, scale=scale),
                            _style_from(row)))
        elif isinstance(row, str) and row.strip() and not is_ocr_no_text_response(row):
            out.append((row.strip(), None, None))
    return out


OCRLine = Tuple[str, Optional[NormalizedRect], Optional[StyleDescriptor]]


def _is_heading_like(text: str, style: Optional[StyleDescriptor]) -> bool:
    stripped = text.strip()
    if not stripped:
        return True
    if style and style.is_bold:
        return True
    letters = [ch for ch in stripped if ch.isalpha()]
    if len(letters) >= 4 and all(ch.isupper() for ch in letters) and len(stripped) <= 65:
        return True
    return False


def _order_ocr_lines(lines: List[OCRLine]) -> List[OCRLine]:
    """Order model-boxed OCR lines column-first (top-to-bottom within each column).

    Vision models sometimes interleave multi-column lines row-by-row. Leaving
    them interleaved breaks both downstream paragraph merging and diagram
    masking. Lines without model boxes keep their original order.
    """
    if len(lines) < 2 or not all(r is not None for _, r, _ in lines):
        return lines

    # Sort preliminarily by y0, x0 so horizontal band splitting is deterministic.
    ordered = sorted(lines, key=lambda item: (item[1].y0, item[1].x0))  # type: ignore[union-attr]
    page_x0 = min(item[1].x0 for item in ordered)  # type: ignore[union-attr]
    page_x1 = max(item[1].x1 for item in ordered)  # type: ignore[union-attr]
    page_w = max(0.2, page_x1 - page_x0)

    def _sort_band(band: List[OCRLine]) -> List[OCRLine]:
        if len(band) <= 1:
            return band
        # Cluster lines into columns by horizontal overlap.
        cols: List[List[OCRLine]] = []
        spans: List[List[float]] = []
        for item in sorted(band, key=lambda it: it[1].x0):  # type: ignore[union-attr]
            r = item[1]
            assert r is not None
            placed = False
            for idx, (cx0, cx1) in enumerate(spans):
                overlap = min(cx1, r.x1) - max(cx0, r.x0)
                min_w = max(1e-4, min(cx1 - cx0, r.x1 - r.x0))
                if overlap > 0.15 * min_w or abs(r.x0 - cx0) <= 0.04:
                    cols[idx].append(item)
                    spans[idx][0] = min(cx0, r.x0)
                    spans[idx][1] = max(cx1, r.x1)
                    placed = True
                    break
            if not placed:
                cols.append([item])
                spans.append([r.x0, r.x1])
        # Sort columns left-to-right; within each column sort top-to-bottom.
        paired = sorted(zip(spans, cols), key=lambda pair: pair[0][0])
        res: List[OCRLine] = []
        for _span, col in paired:
            res.extend(sorted(col, key=lambda it: (it[1].y0, it[1].x0)))  # type: ignore[union-attr]
        return res

    result: List[OCRLine] = []
    band: List[OCRLine] = []
    for item in ordered:
        r = item[1]
        assert r is not None
        if (r.x1 - r.x0) >= 0.56 * page_w:
            result.extend(_sort_band(band))
            band = []
            result.append(item)
        else:
            band.append(item)
    result.extend(_sort_band(band))
    return result


def _group_ocr_lines(lines: List[OCRLine]) -> List[List[OCRLine]]:
    """Group consecutive same-column prose lines into multi-line paragraph blocks.

    Keeps headings, bold lines, short standalone labels/bullets, and plain-text
    fallback lines (without boxes) as individual 1-line blocks.
    """
    if not lines:
        return []
    ordered = _order_ocr_lines(lines)
    groups: List[List[OCRLine]] = []
    for item in ordered:
        text, rect, style = item
        if not groups or rect is None:
            groups.append([item])
            continue
        cur = groups[-1]
        prev_text, prev_rect, prev_style = cur[-1]
        if prev_rect is None:
            groups.append([item])
            continue
        # Never merge across bold/heading boundaries.
        if _is_heading_like(prev_text, prev_style) or _is_heading_like(text, style):
            groups.append([item])
            continue
        col_x0 = min(r.x0 for _, r, _ in cur if r is not None)
        col_x1 = max(r.x1 for _, r, _ in cur if r is not None)
        prev_w = prev_rect.x1 - prev_rect.x0
        curr_w = rect.x1 - rect.x0
        prev_h = max(0.008, prev_rect.y1 - prev_rect.y0)
        curr_h = max(0.008, rect.y1 - rect.y0)
        line_h = max(prev_h, curr_h)
        gap = rect.y0 - prev_rect.y1

        same_left = abs(rect.x0 - col_x0) <= 0.045
        horiz_overlap = (min(col_x1, rect.x1) - max(col_x0, rect.x0)) >= 0.30 * max(1e-4, min(col_x1 - col_x0, curr_w))
        close_vert = -0.006 <= gap <= 0.85 * line_h
        # Avoid merging short standalone bullet items / pin labels; allow short final line if hyphenated or mid-sentence.
        prev_is_prose = (
            prev_w >= 0.16
            or prev_text.rstrip().endswith("-")
            or (len(prev_text.split()) >= 3 and not prev_text.rstrip().endswith((".", "!", "?", ":")))
        )
        # Don't merge a new sentence right after a clearly short concluding line.
        col_w = max(0.18, col_x1 - col_x0)
        prev_ended_short = (
            prev_text.rstrip().endswith((".", "!", "?"))
            and prev_w < 0.72 * col_w
            and text[:1].isupper()
        )
        if same_left and horiz_overlap and close_vert and prev_is_prose and not prev_ended_short:
            cur.append(item)
        else:
            groups.append([item])
    return groups


def _needs_ocr(node: Any) -> bool:
    return bool((getattr(node, "metadata", None) or {}).get("needs_ocr"))
