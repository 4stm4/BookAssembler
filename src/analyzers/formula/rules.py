"""formula: Pure decision logic — no KRM writes, no I/O."""

from src.analyzers.formula.signals import _FORMULA_NUMBER_RE, _MATH_CHARS, _MATH_FONT_HINTS
import re
from statistics import median
from typing import Any, Dict, List, Optional, Tuple
from src.krm.models import (
    ContainerUnit,
    FormulaBlock,
    KnowledgeDocument,
    ParagraphBlock,
    UnknownBlock,
)

def _font_family(block: ParagraphBlock) -> str:
    vl = getattr(block, "visual_layout", None)
    st = getattr(vl, "style", None) if vl else None
    return (getattr(st, "font_family", "") or "").lower() if st else ""

def _math_font(block: ParagraphBlock) -> bool:
    font = _font_family(block)
    return any(hint in font for hint in _MATH_FONT_HINTS)

def _symbol_density(text: str) -> float:
    if not text:
        return 0.0
    hits = sum(1 for ch in text if ch in _MATH_CHARS)
    return hits / len(text)

def _looks_like_formula(text: str) -> bool:
    stripped = text.strip()
    if not stripped or len(stripped) > 120:
        return False
    # An instruction or condition can contain a long inline equation. Its
    # mathematical punctuation must not turn the whole sentence into display math.
    if len(re.findall(r"(?<![а-яё])[а-яё]{3,}(?![а-яё])", stripped, flags=re.I)) >= 2:
        return False
    density = _symbol_density(stripped)
    if density >= 0.15:
        return True
    # Equations without unicode symbols: 'x = a + b^2', 'f(x) = ...'
    if len(stripped) <= 60 and "=" in stripped and len(stripped.split()) <= 8:
        alpha = sum(1 for c in stripped if c.isalpha())
        digits_ops = sum(1 for c in stripped if c.isdigit() or c in "+-*/^=()[]{}")
        if alpha and digits_ops and digits_ops / max(1, alpha) >= 0.5:
            return True
    return False

def _has_ocr_column_rules(block: ParagraphBlock | UnknownBlock) -> bool:
    """Long vertical strokes and wide gaps are evidence of a table row."""
    for inline in block.inlines:
        words = (inline.metadata or {}).get("source_words") or []
        if not words:
            continue
        valid_words = [
            word for word in words
            if isinstance(word, dict)
            and isinstance(word.get("bbox"), (list, tuple))
            and len(word["bbox"]) == 4
            and all(isinstance(v, (int, float)) for v in word["bbox"])
        ]
        text_boxes = [
            word["bbox"] for word in valid_words
            if isinstance(word.get("text"), str)
            and any(char.isalnum() for char in word["text"])
        ]
        if len(text_boxes) < 2:
            continue
        height = median(box[3] - box[1] for box in text_boxes)
        if height <= 0:
            continue
        bars = [
            word["bbox"] for word in valid_words
            if word.get("text") == "|"
            and word["bbox"][3] - word["bbox"][1] >= 1.4 * height
        ]
        ordered = sorted(valid_words, key=lambda word: word["bbox"][0])
        if len(bars) >= 2 and any(right["bbox"][0] - left["bbox"][2] >= .06
                                  for left, right in zip(ordered, ordered[1:])):
            return True
    return False


def _extract_formula_number(text: str) -> Tuple[str, Optional[str]]:
    m = _FORMULA_NUMBER_RE.search(text.rstrip())
    if not m:
        return text, None
    return text[: m.start()].rstrip(), m.group(1)
