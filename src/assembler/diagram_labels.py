"""Translate readable diagram labels without asking a model to redraw connections."""

import json
import math
import re
from collections import defaultdict

from src.agents.router import call_infer, pick


def label_candidates(node):
    """Locate OCR labels that can be replaced without covering a crossing stroke."""
    ink = (node.metadata or {}).get("printed_ink") or {}
    shape, box = ink.get("shape"), ink.get("box")
    if not shape or not box or not isinstance(shape, (list, tuple)) or len(shape) != 2:
        return {}
    rows, cols = shape
    x0, y0, x1, y1 = box
    if min(rows, cols) <= 0 or x1 <= x0 or y1 <= y0:
        return {}
    dx, dy = (x1 - x0) / cols, (y1 - y0) / rows
    lines = defaultdict(list)
    for row, lo, hi in ink.get("runs") or []:
        lines[row].append((lo, hi))
    candidates = {}
    for index, label in enumerate(node.labels or []):
        if not isinstance(label, dict):
            continue
        text = " ".join(str(label.get("text") or "").split())
        if not re.search(r"[A-Za-z]{3,}", text) or "�" in text or len(text) > 120:
            continue
        try:
            ax, ay, bx, by = (float(label[k]) for k in ("x0", "y0", "x1", "y1"))
            lo = max(0, math.floor((ax - x0) / dx) - 1)
            hi = min(cols, math.ceil((bx - x0) / dx) + 1)
            top = max(0, math.floor((ay - y0) / dy) - 1)
            bottom = min(rows, math.ceil((by - y0) / dy) + 1)
        except (KeyError, ValueError, TypeError, OverflowError):
            continue
        if hi-lo < 4 or bottom-top < 4:
            continue
        if any(a < lo < b or a < hi < b for y in range(top, bottom) for a, b in lines[y]):
            continue
        if any(max(lo, a, c) < min(hi, b, d)
               for outer, inner in ((top-1, top), (bottom, bottom-1))
               for a, b in lines[outer] for c, d in lines[inner]):
            continue
        pixels = sum(max(0, min(b, hi) - max(a, lo)) for y in range(top, bottom) for a, b in lines[y])
        if not 0 < pixels < 0.42 * (bottom-top) * (hi-lo):
            continue
        candidates[index] = {"source": text, "box": [x0+lo*dx, y0+top*dy, x0+hi*dx, y0+bottom*dy]}
    return candidates


def localize_diagram_labels(node, image: bytes, target_lang: str):
    """Return locality-preserving label substitutions, or None on inference failure."""
    from src.assembler.diagram_reconstructor import _extract_json_object

    candidates = label_candidates(node)
    if not candidates:
        return {"labels": [], "candidates": 0, "agent_model": ""}
    host, model, kind = pick("vision")
    if not host:
        return None
    items = json.dumps({str(i): v["source"] for i, v in candidates.items()}, ensure_ascii=False)
    prompt = (
        f"Translate the listed diagram labels into {target_lang}. The image supplies context. "
        "Keep register names, assembly mnemonics, hexadecimal values, numbers and formulas. "
        "Keep each key and preserve its information. Keep an unclear label exactly as provided. "
        "Return only a JSON object mapping each original key to the translated label. "
        "Do not add labels, diagram descriptions or a new diagram.\n" + items
    )
    response = call_infer(host, "vision", image_png=image, prompt=prompt, kind=kind,
                          model=model, timeout=120, attempts=1, max_new_tokens=1800)
    answer = _extract_json_object(response or "")
    if answer is None:
        return None
    localized = []
    for index, candidate in candidates.items():
        result = answer.get(str(index))
        if not isinstance(result, str):
            continue
        text, source = " ".join(result.split()), candidate["source"]
        if not text or text == source or len(text) > len(source)*1.6 + 8:
            continue
        if re.findall(r"\d+", text) != re.findall(r"\d+", source):
            continue
        if target_lang.strip().casefold() in ("russian", "ru", "русский") and not re.search(r"[а-яё]", text, re.I):
            continue
        localized.append({"index": index, "text": text, **candidate})
    return {"labels": localized, "candidates": len(candidates), "agent_model": model or ""}
