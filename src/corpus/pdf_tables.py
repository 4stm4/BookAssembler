"""Recover native tables bounded by printed rules and a shared background."""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass

import pymupdf as fitz

from src.adapters.pdf_glyphs import damaged_text, text_blocks
from src.corpus.pdf_layout import replace_pdf_lines
from src.krm.identity import derive_source_id
from src.krm.models import (NormalizedRect, ParagraphBlock, StyledTextSpan, TableBlock, TableCell,
                            TextLineInline, VisualLayout)


@dataclass(frozen=True)
class _Line:
    box: fitz.Rect
    baseline: float
    text: str


def _printed_rules(drawings):
    return [item[1:] for drawing in drawings if drawing["type"] in {"s", "fs"}
            for item in drawing["items"] if item[0] == "l"]


def _baselines(lines):
    rows = []
    for line in sorted(lines, key=lambda line: (line.baseline, line.box.x0)):
        if not rows or line.baseline - rows[-1][0].baseline > 2.6:
            rows.append([])
        rows[-1].append(line)
    return [sorted(row, key=lambda line: line.box.x0) for row in rows]


def _cell_text(lines):
    value = ""
    for line in lines:
        text = line.text
        if value.endswith("-") and len(value) >= 3 and value[-2].isalpha() and text[:1].islower():
            value = value[:-1] + text
        else:
            value = f"{value} {text}".lstrip()
    return re.sub(r"\s*([←→])\s*", r" \1 ", value)


def _shaded_rows(bounds, rules, lines):
    horizontal = sorted({round((a.y + b.y) / 2, 1) for a, b in rules if abs(a.y - b.y) <= .5
                         and abs(min(a.x, b.x) - bounds.x0) <= 2.5
                         and abs(max(a.x, b.x) - bounds.x1) <= 2.5
                         and bounds.y0 - 1 <= a.y <= bounds.y1 + 1})
    if len(horizontal) < 3 or abs(horizontal[0] - bounds.y0) > 1.6 or abs(horizontal[-1] - bounds.y1) > 1.6:
        return None
    segments = Counter()
    for a, b in rules:
        if abs(a.x - b.x) <= .5 and bounds.x0 + 4 < a.x < bounds.x1 - 4:
            segments[round(a.x, 1)] += max(0, min(max(a.y, b.y), bounds.y1) - max(min(a.y, b.y), bounds.y0))
    vertical = sorted(x for x, length in segments.items() if length > .7 * bounds.height)
    bands = [_baselines([line for line in lines if top <= line.baseline < bottom
                        and bounds.x0 - 1 <= line.box.x0 < bounds.x1])
             for top, bottom in zip(horizontal, horizontal[1:])]
    rows = [row for band in bands for row in band]
    if len(rows) < 5 or any(damaged_text(line.text) for row in rows for line in row):
        return None

    if vertical:
        cuts = vertical
    else:
        if sum(len(band) == 1 and len(band[0]) == 1 for band in bands) < 2:
            return None
        starts = Counter(round(line.box.x0) for band in bands if len(band) > 1 for row in band for line in row)
        aligned = sorted(x for x, count in starts.items() if count >= max(3, .4 * max(starts.values())))
        if len(aligned) < 3 or aligned[0] > bounds.x0 + .12 * bounds.width:
            return None
        cuts = [x - 2 for x in aligned[1:]]
    if not 2 <= len(cuts) + 1 <= 12 or any(
        line.box.x0 < cut - 1.5 and line.box.x1 > cut + (1.5 if vertical else 4)
        for band in bands if vertical or len(band) > 1 for row in band for line in row for cut in cuts
    ):
        return None

    result = []
    for band in bands:
        if not vertical and len(band) == 1 and len(band[0]) == 1:
            result.append([band[0]])
            continue
        for row in band:
            cells = [[] for _ in range(len(cuts) + 1)]
            for line in row:
                column = sum(line.box.x0 >= cut - .5 for cut in cuts)
                cells[column].append(line)
            if vertical or cells[0]:
                if sum(bool(cell) for cell in cells) < 2:
                    return None
                result.append(cells)
            elif result and len(result[-1]) == len(cells):
                for previous, continued in zip(result[-1], cells, strict=True):
                    previous.extend(continued)
            else:
                return None
    return result, ([bounds.x0, *cuts, bounds.x1])


def _normalized(box, page):
    return NormalizedRect(*(max(0, min(1, v / length))
                            for v, length in zip(box, (page.rect.width, page.rect.height) * 2, strict=True)))


def _inside(rect, bounds):
    return (bounds.x0 - .003 <= (rect.x0 + rect.x1) / 2 < bounds.x1 + .003
            and bounds.y0 <= rect.y1 - .21 * (rect.y1 - rect.y0) < bounds.y1)


def restore_shaded_tables(doc, page, source_uri):
    draws = page.get_drawings()
    backgrounds = [path["rect"] for path in draws if path["type"] == "f" and path.get("fill")
                   and min(path["fill"]) >= .45 and min(path["fill"]) < .975
                   and len(path["items"]) == 1 and path["items"][0][0] == "re"
                   and .25 * page.rect.width <= path["rect"].width
                   and 35 <= path["rect"].height <= .85 * page.rect.height]
    if not backgrounds or not (rules := _printed_rules(draws)):
        return
    flags = fitz.TEXT_PRESERVE_WHITESPACE
    native = [_Line(fitz.Rect(line["bbox"]), line["spans"][0]["origin"][1],
                    " ".join("".join(span["text"] for span in line["spans"]).split()))
              for block in text_blocks(page, flags) for line in block.get("lines", ())
              if line["dir"][0] > .99 and line["spans"]]
    native = [line for line in native if line.text]
    root = doc.root_containers[0]
    for background in backgrounds:
        measured = _shaded_rows(background, rules, native)
        if not measured:
            continue
        rows, columns = measured
        bounds = _normalized(background, page)
        grid = []
        for row in rows:
            members = [line for cell in row for line in cell]
            top = max(background.y0, min(line.box.y0 for line in members))
            bottom = min(background.y1, max(line.box.y1 for line in members))
            grid.append([
                TableCell(col_span=len(columns) - 1 if len(row) == 1 else 1,
                          visual_layout=VisualLayout(_normalized((columns[index], top,
                                                                  columns[-1] if len(row) == 1 else columns[index + 1],
                                                                  bottom), page)),
                          content=[ParagraphBlock(inlines=[TextLineInline(spans=[StyledTextSpan(text=_cell_text(cell))])])]
                          if cell else [])
                for index, cell in enumerate(row)
            ])
        table = TableBlock(id=derive_source_id("native-shaded-grid", source_uri, 0, bounds, "native"),
                           parent_container_id=root.id, visual_layout=VisualLayout(bounds, page_or_screen_index=0),
                           row_count=len(grid), column_count=len(columns) - 1, grid=grid,
                           metadata={"extraction_method": "pdf_vector_table", "native_positioned_grid": True})
        replace_pdf_lines(root, lambda box: _inside(box, bounds), table)
