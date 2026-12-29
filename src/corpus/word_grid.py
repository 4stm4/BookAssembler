"""Recover small printed word grids from the text and rules of scanned pages."""

from dataclasses import dataclass
from statistics import median

import numpy as np
import pymupdf as fitz

from src.analyzers.base import AnalyzerManifest, BaseAnalyzer, KRMPermission
from src.analyzers.source_io import resolve_source_path
from src.krm.identity import derive_composite_id
from src.krm.models import (NormalizedRect, ParagraphBlock, StyledTextSpan, TableBlock,
                            TableCell, TextLineInline, UnknownBlock, VisualLayout)


@dataclass(frozen=True)
class Entry:
    block: UnknownBlock | ParagraphBlock
    inline: TextLineInline
    text: str
    box: NormalizedRect

    @property
    def middle(self) -> float:
        return (self.box.y0 + self.box.y1) / 2

    @property
    def height(self) -> float:
        return self.box.y1 - self.box.y0


def _rows(entries: list[Entry]) -> list[list[Entry]]:
    rows: list[list[Entry]] = []
    for entry in sorted(entries, key=lambda e: e.middle):
        if rows and abs(entry.middle - rows[-1][0].middle) <= .35 * entry.height:
            rows[-1].append(entry)
        else:
            rows.append([entry])
    return [sorted(row, key=lambda e: e.box.x0) for row in rows]


def _gaps(rows: list[list[Entry]]) -> list[tuple[float, float]]:
    return [(max(row[c].box.x1 for row in rows), min(row[c + 1].box.x0 for row in rows))
            for c in range(len(rows[0]) - 1)]


def _bands(entries: list[Entry]) -> list[list[list[Entry]]]:
    bands: list[list[list[Entry]]] = []
    for row in _rows(entries):
        above = bands[-1][-1] if bands else []
        if (len(row) >= 3 and len(row) == len(above)
                and row[0].middle - above[0].middle <= 1.6 * row[0].height
                and all(abs(a.box.x0 - b.box.x0) <= .035 for a, b in zip(row, above, strict=True))
                and all(right - left >= .012 for left, right in _gaps([*bands[-1], row]))):
            bands[-1].append(row)
        else:
            bands.append([row])
    return [band for band in bands if len(band) >= 3]


def _bounded(entries: list[Entry]) -> NormalizedRect:
    return NormalizedRect(min(e.box.x0 for e in entries), min(e.box.y0 for e in entries),
                          max(e.box.x1 for e in entries), max(e.box.y1 for e in entries))


def _printed_rules(page, rows: list[list[Entry]]) -> bool:
    top = median(e.middle for e in rows[0])
    bottom = median(e.middle for e in rows[-1])
    width, height = page.rect.width, page.rect.height
    minimum = max(2, (len(rows[0]) - 1) // 2 + 1)
    found = 0
    for left, right in _gaps(rows):
        clip = fitz.Rect(left * width, top * height, right * width, bottom * height)
        pix = page.get_pixmap(matrix=fitz.Matrix(3, 3), clip=clip, colorspace=fitz.csGRAY)
        gray = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width)
        # A separator runs through several printed rows; the occasional
        # ascender or illustration edge covers only part of that interval.
        found += bool(gray.size and np.any((gray < 170).mean(axis=0) >= .65))
    return found >= minimum


def _cells(rows: list[list[Entry]]) -> list[list[TableCell]]:
    return [[TableCell(visual_layout=VisualLayout(e.box), content=[
        ParagraphBlock(inlines=[TextLineInline(spans=[StyledTextSpan(text=e.text)])]),
    ]) for e in row] for row in rows]


class CorpusWordGrids(BaseAnalyzer):
    def __init__(self):
        super().__init__(AnalyzerManifest(
            name="CorpusWordGrids", version="1.0.0", description="Read printed word exercises as rows",
            depends_on=["PrintedLinesAnalyzer"],
            krm_permissions={KRMPermission.READ, KRMPermission.INSERT,
                             KRMPermission.MUTATE_ATTRIBUTES, KRMPermission.TOMBSTONE},
        ))

    def run(self, doc, rg, kg, context=None):
        source = resolve_source_path(doc)
        if not source:
            return
        with fitz.open(source) as pdf:
            page = pdf[0]
            if not page.get_images() or page.get_drawings():
                return
            for root in doc.root_containers:
                entries = []
                for block in root.children:
                    if not isinstance(block, (UnknownBlock, ParagraphBlock)) or block.is_tombstoned:
                        continue
                    if not all(getattr(inline.visual_layout, "bounding_box", None) for inline in block.inlines):
                        continue
                    for inline in block.inlines:
                        text = " ".join(getattr(s, "text", "") for s in inline.spans).strip()
                        box = getattr(inline.visual_layout, "bounding_box", None)
                        word = text.replace("-", "").replace("‐", "").replace("\u00ad", "")
                        if box and 2 <= len(text) <= 14 and word.isalpha():
                            entries.append(Entry(block, inline, text, box))
                for band in _bands(entries):
                    if _printed_rules(page, band):
                        self._insert(root, band)

    @staticmethod
    def _insert(root, rows: list[list[Entry]]) -> None:
        entries = [entry for row in rows for entry in row]
        affected = {id(e.block): e.block for e in entries}
        removed = {id(e.inline) for e in entries}
        at = next(i for i, block in enumerate(root.children) if id(block) in affected)
        table = TableBlock(
            id=derive_composite_id("word-grid", *(f"{e.block.id}/{e.middle:.6f}/{e.box.x0:.6f}" for e in entries)),
            parent_container_id=root.id, provenance_info=entries[0].block.provenance_info,
            visual_layout=VisualLayout(_bounded(entries)), row_count=len(rows), column_count=len(rows[0]),
            grid=_cells(rows), metadata={"word_grid": True, "extraction_method": "pdf_text_layer"},
        )
        for block in affected.values():
            rest = [inline for inline in block.inlines if id(inline) not in removed]
            if not rest:
                block.is_tombstoned = True
                block.metadata = {**(block.metadata or {}), "tombstone_reason": "merged_into_word_grid"}
                continue
            boxes = [inline.visual_layout.bounding_box for inline in rest]
            block.inlines = rest
            if block.visual_layout is not None:
                block.visual_layout.bounding_box = NormalizedRect(min(b.x0 for b in boxes), min(b.y0 for b in boxes),
                                                                   max(b.x1 for b in boxes), max(b.y1 for b in boxes))
            else:
                block.visual_layout = VisualLayout(
                    NormalizedRect(min(b.x0 for b in boxes), min(b.y0 for b in boxes),
                                   max(b.x1 for b in boxes), max(b.y1 for b in boxes))
                )
            # Printed lines described the original block, including moved ink.
            block.metadata = {k: v for k, v in (block.metadata or {}).items() if k != "printed_lines"}
        root.children.insert(at, table)
