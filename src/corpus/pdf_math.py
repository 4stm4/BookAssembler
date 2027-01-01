"""Assemble numbered PDF displays from positioned native glyph runs."""

from __future__ import annotations

import re
from dataclasses import dataclass

import pymupdf as fitz

from src.adapters.pdf_glyphs import damaged_text, text_blocks
from src.corpus.pdf_layout import replace_pdf_lines
from src.krm.identity import derive_source_id
from src.krm.models import FormulaBlock, NormalizedRect, VisualLayout


_NUMBER = re.compile(r"\((\d+(?:[.-]\d+)+)\)")
_LIMIT_OPERATOR = re.compile(r"[∏∑]")
_RELATION = re.compile(r"[=≈≠≤≥]")


@dataclass
class _Run:
    bbox: fitz.Rect
    baseline: float
    size: float
    text: str
    scripts: bool


def _script(marker, value):
    return marker + (value if len(value) == 1 else "{" + value + "}")


def _read_run(line):
    spans = line["spans"]
    size = max(span["size"] for span in spans if span["text"].strip())
    baseline = next(span["origin"][1] for span in spans if span["size"] >= size * .94 and span["text"].strip())
    reading, mark, shifted = "", "", ""
    scripts = False
    for span in spans:
        delta = span["origin"][1] - baseline
        direction = ("_" if delta > 0 else "^") if abs(delta) > .08 * size and span["size"] < .88 * size else ""
        if direction != mark and shifted:
            reading += _script(mark, shifted)
            shifted = ""
        if direction:
            shifted += span["text"].strip()
            scripts = True
        else:
            reading += span["text"]
        mark = direction
    if shifted:
        reading += _script(mark, shifted)
    reading = re.sub(r"\s*(?:\.\.\.|…)\s*", " … ", reading)
    reading = re.sub(r"\s*([≈≠≤≥])\s*", r" \1 ", reading)
    return _Run(fitz.Rect(line["bbox"]), baseline, size, reading.strip(), scripts)


def _expression(run):
    return (run.scripts and len(run.text) <= 180 and not re.search(r"[A-Za-z]{4,}|[А-Яа-яЁё]{4,}", run.text)
            and any(symbol in run.text for symbol in "=≈≠≤≥|∏∑"))


def _assemble(tag, nearby):
    body = [run for run in nearby if abs(run.baseline - tag.baseline) <= .22 * tag.size]
    if len(body) == 1 and _expression(body[0]) and _RELATION.search(body[0].text):
        return body[0].text, body
    if len(body) != 2 or not _RELATION.fullmatch(body[0].text) or not _expression(body[1]):
        return None
    op = [run for run in nearby if _LIMIT_OPERATOR.fullmatch(run.text)
          and body[0].bbox.x1 < run.bbox.x0 < body[1].bbox.x0 < run.bbox.x1 + .5 * tag.size]
    if len(op) != 1:
        return None
    operator, = op
    limits = [run for run in nearby if not any(run is other for other in [operator, *body])
              and operator.bbox.x0 - 1 <= (run.bbox.x0 + run.bbox.x1) / 2 <= operator.bbox.x1 + 1
              and run.size < .88 * operator.size and re.fullmatch(r"[a-zA-Z0-9=+−-]{1,12}", run.text)]
    top = [run for run in limits if tag.baseline - 1.8 * tag.size <= run.baseline < operator.baseline]
    bottom = [run for run in limits if tag.baseline < run.baseline <= tag.baseline + 1.8 * tag.size]
    preceding = [run for run in nearby if tag.baseline - 3 * tag.size <= run.baseline < tag.baseline - 1.5 * tag.size
                 and _expression(run) and _RELATION.search(run.text) and run.bbox.x0 < body[0].bbox.x0
                 and run.bbox.x1 > body[1].bbox.x1]
    if len(top) != 1 or len(bottom) != 1 or len(preceding) != 1:
        return None
    limits_text = _script("_", bottom[0].text) + _script("^", top[0].text)
    return (f"{preceding[0].text}\n{body[0].text} {operator.text}{limits_text} {body[1].text}",
            [*preceding, *body, operator, *limits])


def restore_numbered_displays(doc, page, source_uri):
    if not any(word[0] > .65 * page.rect.width and _NUMBER.fullmatch(word[4])
               for word in page.get_text("words")):
        return
    flags = fitz.TEXT_PRESERVE_WHITESPACE
    runs = [_read_run(line) for block in text_blocks(page, flags) for line in block.get("lines", ())
            if line["dir"][0] > .99 and any(span["text"].strip() for span in line["spans"])]
    runs = [run for run in runs if run.text and not damaged_text(run.text)]
    size = (page.rect.width, page.rect.height) * 2
    root = doc.root_containers[0]
    for tag in runs:
        if tag.bbox.x0 <= .65 * page.rect.width or not (number := _NUMBER.fullmatch(tag.text)):
            continue
        nearby = sorted((run for run in runs if .22 * page.rect.width <= run.bbox.x0 < tag.bbox.x0
                         and tag.baseline - 3 * tag.size <= run.baseline <= tag.baseline + 1.8 * tag.size),
                        key=lambda run: run.bbox.x0)
        assembled = _assemble(tag, nearby)
        if not assembled:
            continue
        text, members = assembled
        rect = fitz.Rect(tag.bbox)
        for run in members:
            rect |= run.bbox
        bounds = NormalizedRect(*(max(0, min(1, v / n)) for v, n in zip(rect, size, strict=True)))
        formula = FormulaBlock(id=derive_source_id("native-display", source_uri, 0, bounds, text),
                               latex_expression=text, formula_number=number[1], is_numbered=True,
                               parent_container_id=root.id, visual_layout=VisualLayout(bounds),
                               metadata={"extraction_method": "pdf_numbered_math",
                                         "formula_number_bbox": [round(v / n * 1_000_000)
                                                                 for v, n in zip(tag.bbox, size, strict=True)]})
        parts = [tag, *members]

        def belongs(box):
            inline = fitz.Rect(box.x0 * size[0], box.y0 * size[1], box.x1 * size[0], box.y1 * size[1])
            return any((inline & part.bbox).get_area() >= .85 * inline.get_area() > 0 for part in parts)

        replace_pdf_lines(root, belongs, formula)
