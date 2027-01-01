"""One checkpointable physical page through the existing KRM analyzers."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import re
import subprocess
from collections import Counter, defaultdict
from copy import copy
from dataclasses import replace
from pathlib import Path
from statistics import median
from xml.etree.ElementTree import ParseError

import cv2
import numpy as np
import pymupdf as fitz

from src.adapters.djvu_adapter import djvu_page_count, djvu_render_pdf, hidden_blocks
from src.adapters.pdf_adapter import PdfSourceAdapter
from src.adapters.pdf_glyphs import damaged_text, drawing_fonts, text_blocks
from src.analyzers import create_default_pipeline
from src.analyzers.access import block_text, lines, page_of, positioned_text
from src.analyzers.base import AnalyzerManifest, BaseAnalyzer, KRMPermission
from src.analyzers.ocr import OCRAnalyzer
from src.analyzers.ocr.rules import _needs_ocr, _rect_from
from src.analyzers.paragraph.rules import lines_of
from src.analyzers.pipeline import PipelineRunner
from src.analyzers.source_io import bound_page_source, resolve_source_path
from src.corpus.figure_labels import diagram_label_mask, nearby_label_definitions, positioned_labels
from src.corpus.inventory import digest
from src.corpus.line_wrap import join_scan_wraps
from src.corpus.local_ocr import read_crop, read_digit_group, read_fraction_digits
from src.corpus.math_layout import exercise_text, mark_exercise_lines, remove_edge_strokes
from src.corpus.math_ocr import (bevelled_fraction_crops, display_equal_sign, display_row_bands, has_math_layout,
                                hocr_lines, matching_fraction_digits, math_repairs, merge_math_lines, positioned_math_words,
                                reread_display_groups, reread_display_symbols, reread_equations)
from src.corpus.numeric_grid import recover_numeric_grids
from src.corpus.ocr_layout import flatten_scan_light, scan_text_angle, shadowed_binding, spread_gutter, spread_regions
from src.corpus.pdf_diagrams import restore_native_diagrams, retain_native_diagram_labels
from src.corpus.pdf_layout import join_native_pdf_wraps, native_pdf_spellings
from src.corpus.pdf_math import restore_numbered_displays
from src.corpus.pdf_tables import restore_shaded_tables
from src.corpus.printed_math import (locate_unread_indices, restore_printed_math, restore_scan_indices,
                                     restore_scan_symbols)
from src.corpus.ruled_scan import is_scan_table_caption, recover_captioned_tables
from src.corpus.scan_coordinates import restore_scan_coordinates
from src.corpus.scan_figures import read_paired_scale
from src.corpus.scan_footnotes import (footnote_groups, has_footnote_rule, is_rule_only, positioned_marker,
                                      read_footnote, refine_note_words)
from src.corpus.scan_prose import (restore_binding_ends, restore_cropped_prose, restore_prose_marks,
                                  restore_scan_prose)
from src.corpus.text import is_numbered_folio, nfc, normalize_block
from src.corpus.vision_ocr import LocalVision, reread_spread
from src.corpus.word_grid import CorpusWordGrids
from src.graph.knowledge_graph import KnowledgeGraph
from src.graph.reading_graph import ReadingGraph
from src.krm.identity import derive_composite_id, derive_source_id
from src.krm.models import (DOCUMENT_CONTAINER, BlankPageBlock, CaptionBlock, CodeBlock, ContainerUnit, EphemeraBlock,
                            FigureBlock, FootnoteBlock, FormulaBlock, ListItemBlock, NormalizedRect, ParagraphBlock, StyledTextSpan,
                            TableBlock, TableCell, TextLineInline, UnknownBlock, VisualLayout)
from src.krm.traversal import walk

LOCAL_ANALYZERS_EXCLUDED = {
    "PageAgentAnalyzer", "LLMRefinementAnalyzer", "VisionFallbackAnalyzer", "EntityExtractorAnalyzer",
    "ProperNounExtractorAnalyzer", "CitationLinkerAnalyzer",
}
FIGURE_DEPENDENCY = re.compile(r"\b(?:по (?:рисунк|чертеж)|на (?:рисунк|чертеж)|см\.\s*рис\.|см\.\s*чертеж)", re.I)
_FIGURE_ASIDE = re.compile(
    r"\([^()]{0,120}\bна\s+(?:рисунке|чертеже)\s+не\s+"
    r"(?:проводятся|показан[аоы]?|изображ[её]н[аоы]?|нанес[её]н[аоы]?)[.!]?\)",
    re.I,
)
_PARENTHETICAL = re.compile(r"\([^()]{0,180}\)")
_SOFT_OCR_WRAP = re.compile(r"(?<=[а-яё])-\s+(?=[а-яё])", re.I)
_INLINE_ASSIGNMENT = re.compile(r"(?<!\w)[a-zа-яα-ω][0-9₀-₉]{0,2}[*′']?\s*[=≈≥≤<>]\s*[+−-]?\s*\d", re.I)
_STANDARD_HEADER = re.compile(r"^(?:государственный|межгосударственный|национальный) стандарт\b", re.I)
_FRAMED_FOLIO = re.compile(r"[-–—]\s*\d{1,4}\s*[-–—]")
_FIGURE_NUMBER = re.compile(r"(?:[РP][иuи][сc]|Fig)\.\s*(\d{1,4}(?:[.-]\d{1,3})?)\s*\.?", re.I)


def _standard_masthead(lines: list[dict]) -> tuple[int, int] | None:
    """The document designation and parallel title belong to the masthead."""
    top = next((line["bbox"][1] for line in lines
                if line["bbox"][1] <= 140 and _STANDARD_HEADER.match(line["text"])), None)
    if top is None or not any(top < line["bbox"][1] <= top + 110 and line["text"].strip() == "ГОСТ"
                              for line in lines):
        return None
    end = min((line["bbox"][1] for line in lines if line["bbox"][1] > top + 110
               and re.match(r"^(?:Постановлением|Утвержд[её]н|Дата введения)\b", line["text"], re.I)),
              default=top + 220)
    return top, min(end, top + 240)


def _requires_figure(text: str) -> bool:
    def without_qualifying_aside(match):
        original = match[0]
        reading = _SOFT_OCR_WRAP.sub("", original)
        return "" if _FIGURE_ASIDE.fullmatch(reading) else original

    return bool(FIGURE_DEPENDENCY.search(_PARENTHETICAL.sub(without_qualifying_aside, text)))


def physical_count(path: Path, fmt: str) -> int:
    if fmt == "djvu":
        return djvu_page_count(path)
    with fitz.open(str(path)) as pdf:
        if not len(pdf) or pdf.needs_pass:
            raise ValueError("DOCUMENT_UNREADABLE")
        return len(pdf)


def page_view(path: Path, fmt: str, index: int, target: Path) -> dict:
    if fmt == "djvu":
        djvu_render_pdf(path, index, target)
        return {"rotation": 0, "coordinate_origin": "djvu-bottom-left"}
    with fitz.open(str(path)) as source, fitz.open() as view:
        rotation, label = source[index].rotation, source[index].get_label()
        view.insert_pdf(source, from_page=index, to_page=index, links=False, annots=False)
        if rotation:
            view[0].remove_rotation()
        view.save(str(target), garbage=3, deflate=True)
    return {"rotation": rotation, "printed_label": label or None, "coordinate_origin": "pdf-top-left"}


def _ocr_image(path: str, page: int, region, max_edge: int, max_scale: float, *, scale_to_clip=False):
    with fitz.open(path) as pdf:
        source = pdf[page]
        clip = None if region is None else fitz.Rect(
            region.x0 * source.rect.width, region.y0 * source.rect.height,
            region.x1 * source.rect.width, region.y1 * source.rect.height,
        )
        bounds = clip if scale_to_clip and clip is not None else source.rect
        scale = min(max_scale, max_edge / max(bounds.width, bounds.height))
        return source.get_pixmap(matrix=fitz.Matrix(scale, scale), clip=clip,
                                 colorspace=fitz.csGRAY, alpha=False)


def _ocr_box(box, width: int, height: int) -> list[int]:
    return [round(1000 * value / size) for value, size in zip(box, (width, height) * 2, strict=True)]


def _tesseract_hocr(png: bytes, language: str, segmentation: str, timeout: int):
    response = subprocess.run(["tesseract", "stdin", "stdout", "-l", language, "--psm", segmentation,
                               "-c", "hocr_char_boxes=1", "hocr"],
                              input=png, capture_output=True, timeout=timeout, check=True,
                              env={**os.environ, "OMP_THREAD_LIMIT": "1"})
    return hocr_lines(response.stdout)


def pdf_assessment_lines(view: Path) -> list[dict]:
    """Retain positioned PDF text before layout can hide it inside another block."""
    with fitz.open(view) as document:
        page = document[0]
        width, height = page.rect.width, page.rect.height
        found = {}

        def normalized(box):
            return tuple(round(min(1, max(0, v / size)) * 1_000_000)
                         for v, size in zip(box, (width, height) * 2, strict=True))

        def add(text, box, method):
            text = " ".join(text.split())
            bounds = normalized(box)
            if not text or damaged_text(text):
                return
            if bounds[0] < bounds[2] and bounds[1] < bounds[3]:
                found.setdefault((bounds, text), {"bbox": list(bounds), "text": text, "method": method})

        flags = fitz.TEXT_PRESERVE_WHITESPACE
        for block in text_blocks(page, flags):
            for line in block.get("lines", ()):
                add("".join(span["text"] for span in line["spans"]), line["bbox"], "pdf_text_layer")
        if not found:
            return []  # Fully scanned pages already go through the existing OCR analyzer.

        native = list(found.values())
        images = {tuple(info["bbox"]) for info in page.get_image_info()}
        for bounds in sorted(images):
            clip = fitz.Rect(bounds) & page.rect
            if not .02 <= clip.get_area() / page.rect.get_area() <= .75:
                continue
            scale = min(4.0, 1800 / max(clip.width, clip.height))
            pix = page.get_pixmap(matrix=fitz.Matrix(scale, scale), clip=clip, colorspace=fitz.csGRAY, alpha=False)
            gray = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width)
            clean = diagram_label_mask(gray)
            definitions = nearby_label_definitions(native, normalized(clip)) if clean is not None else {}
            raster = []
            for view_gray in (gray,) if clean is None else (clean, gray):
                ok, png = cv2.imencode(".png", view_gray)
                if not ok:
                    continue
                try:
                    lines = _tesseract_hocr(png.tobytes(), "rus+eng", "11", 8)
                except (OSError, subprocess.SubprocessError, ParseError):
                    continue
                for line in lines:
                    raster.extend(positioned_labels(line, definitions))
                if raster:
                    break
            for text, label_box in raster:
                box = [(value + offset) / scale for value, offset in zip(label_box, (pix.x, pix.y) * 2, strict=True)]
                add(text, box, "figure_ocr")
    return list(found.values())


def _read_equation(gray):
    encoded, png = cv2.imencode(".png", gray)
    if not encoded:
        return None
    try:
        result = _tesseract_hocr(png.tobytes(), "eng", "7", 6)
    except (OSError, subprocess.SubprocessError, ParseError):
        return None
    return result[0] if len(result) == 1 else None


def _read_display(gray):
    observations = {}

    def read(top, bottom, mode, left=0, right=None):
        tile = cv2.copyMakeBorder(gray[top:bottom, left:right], 12, 12, 12, 12, cv2.BORDER_CONSTANT, value=255)
        encoded, png = cv2.imencode(".png", tile)
        if not encoded:
            return []
        try:
            result = _tesseract_hocr(png.tobytes(), "rus+eng", mode, 8)
        except (OSError, subprocess.SubprocessError, ParseError):
            return []

        def unpad(box):
            x0, y0, x1, y1 = box
            return x0 - 12 + left, y0 - 12 + top, x1 - 12 + left, y1 - 12 + top

        return [replace(line, box=unpad(line.box), words=[(value, unpad(box)) for value, box in line.words],
                        glyphs=[replace(glyph, box=unpad(glyph.box)) for glyph in line.glyphs])
                for line in result]

    def reread_fraction(line, top, bottom):
        equals = next((i for i, (word, _) in enumerate(line.words) if "=" in word), None)
        if equals is None:
            return line
        # Read only the isolated operand before the next prose or unit word.
        after = next((i for i in range(equals + 1, len(line.words))
                      if re.match(r"[a-zа-яё]{2,}\.", line.words[i][0], re.I)), None)
        if after is None:
            return line
        marker, eq_box = line.words[equals]
        if not marker.startswith("=") or not re.search(r"\d|[/⁄]", " ".join(w for w, _ in line.words[equals:after])):
            return line
        equals_glyph = next((glyph.box for glyph in line.glyphs
                             if glyph.text == "=" and eq_box[0] <= glyph.box[0] < eq_box[2]), None)
        if equals_glyph is None and marker.strip("="):
            measured = display_equal_sign(gray[top:bottom])
            if measured is None:
                return line
            x0, y0, x1, y1 = measured
            if not eq_box[0] - .15 * (bottom - top) <= x0 <= eq_box[2]:
                return line
            equals_glyph = x0, y0 + top, x1, y1 + top
        mark_box = equals_glyph or eq_box
        spacing = max(2, round(.10 * (bottom - top)))
        left, right = mark_box[2], line.words[after][1][0]
        readings = []
        for margin, contrast in ((spacing, 9), (0, 14), (2 * spacing, 6)):
            origin = max(0, left - margin)
            crop = gray[top:bottom, origin:right + margin]
            operand = bevelled_fraction_crops(crop, contrast)
            if operand:
                if operand.left == 0 or operand.right >= crop.shape[1]:
                    continue
                numerator = read_fraction_digits(operand.numerator)
                denominator = read_fraction_digits(operand.denominator)
                if numerator:
                    readings.append((numerator, denominator, origin + operand.left, origin + operand.right, operand))
        if not readings:
            return line
        observations[id(line)] = (equals, after, mark_box, top, bottom, readings)
        return line

    def resolve_fraction(line, donors):
        if id(line) not in observations:
            return line
        equals, after, mark_box, top, bottom, readings = observations[id(line)]
        direct = defaultdict(list)
        for numerator, denominator, left, right, part in readings:
            if denominator:
                direct[f"{numerator}/{denominator}"].append((left, right))
        if not direct:
            for numerator, _, left, right, part in readings:
                for num, den, other_left, _, other in donors:
                    if (num == numerator and abs(left - other_left) < .32 * (bottom - top)
                            and matching_fraction_digits(part.denominator, other.denominator)):
                        direct[f"{num}/{den}"].append((left, right))
            if len(direct) != 1:
                return line
        fraction, positions = max(direct.items(), key=lambda result: len(result[1]))
        if len(direct) > 1 and len(positions) < 2:
            return line
        start, end = positions[0]
        words = [*line.words[:equals], ("=", mark_box),
                 (fraction, (start, top, end, bottom)), *line.words[after:]]
        return replace(line, text=" ".join(value for value, _ in words), words=words)

    def read_row(top, bottom):
        baseline = [reread_fraction(reread_display_symbols(gray, line, read_digit_group), top, bottom)
                    for line in read(top, bottom, "7")]
        if any(line.text.count("=") == 1 for line in baseline):
            return baseline
        sign = display_equal_sign(gray[top:bottom])
        if sign is None:
            return baseline
        x0, y0, x1, y1 = sign
        before = read(top, bottom, "7", right=x0)
        after = read(top, bottom, "7", left=x1)
        if len(before) != 1 or len(after) != 1:
            return baseline
        left, right = [reread_display_symbols(gray, line, read_digit_group) for line in (before[0], after[0])]
        joined = replace(left, text=f"{left.text} = {right.text}", glyphs=[],
                         box=(left.box[0], min(left.box[1], top + y0, right.box[1]),
                              right.box[2], max(left.box[3], top + y1, right.box[3])),
                         words=[*left.words, ("=", (x0, top + y0, x1, top + y1)), *right.words])
        return [reread_fraction(joined, top, bottom)]

    block = read(0, gray.shape[0], "6")
    isolated = [line for top, bottom in display_row_bands(gray) for line in read_row(top, bottom)]
    donors = []
    for line in isolated:
        if id(line) not in observations:
            continue
        complete = [item for item in observations[id(line)][-1] if item[1]]
        if len(complete) >= 2 and len({item[:2] for item in complete}) == 1:
            donors.extend(complete)
    isolated = [resolve_fraction(line, donors) for line in isolated]
    return max((isolated, block), key=lambda rows: (
        sum("=" in line.text for line in rows), -sum("=" not in line.text for line in rows)))


def _read_raised_digit(ink):
    scale = 44 / ink.shape[0]
    digit = cv2.resize(255 - 255 * ink, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    tile = cv2.copyMakeBorder(digit, 16, 16, 20, 20, cv2.BORDER_CONSTANT, value=255)
    ok, png = cv2.imencode(".png", tile)
    if not ok:
        return ""
    try:
        result = subprocess.run(["tesseract", "stdin", "stdout", "-l", "eng", "--psm", "10",
                                 "-c", "tessedit_char_whitelist=0123456789"], input=png.tobytes(),
                                capture_output=True, timeout=4, check=True,
                                env={**os.environ, "OMP_THREAD_LIMIT": "1"})
    except (OSError, subprocess.SubprocessError):
        return ""
    return result.stdout.decode("ascii", errors="ignore").strip()


def _math_ocr(image, baseline: list[dict], *, segmentation: str = "3", equations: bool = False, angle: float = 0,
              flatten: bool = False):
    gray = np.frombuffer(image.samples, dtype=np.uint8).reshape(image.height, image.width)
    if flatten:
        gray = flatten_scan_light(gray)
        angle = scan_text_angle(gray) or angle
    inverse = None
    if angle:
        size = np.array([image.width, image.height])
        transform = cv2.getRotationMatrix2D(tuple(size / 2), angle, 1)
        expanded = np.ceil(np.abs(transform[:, :2]) @ size).astype(int)
        transform[:, 2] += (expanded - size) / 2
        gray = cv2.warpAffine(gray, transform, tuple(expanded), borderValue=255)
        inverse = cv2.invertAffineTransform(transform)
    png = image.tobytes("png")
    if flatten or angle:
        ok, encoded = cv2.imencode(".png", gray)
        if not ok:
            return None
        png = encoded.tobytes()
    lines = _tesseract_hocr(png, "rus+eng", segmentation, 90)
    # A sharper raster may still make page segmentation worse. Retain the
    # original OCR if the retry loses a significant part of its coverage.
    if (len(lines) < .85 * len(baseline)
            or sum(len(line.text) for line in lines) < .9 * sum(len(line["text"]) for line in baseline)):
        return None

    if equations:
        lines = reread_equations(gray, lines, _read_equation)
    edits = math_repairs(gray, lines)

    def source_box(box):
        if inverse is not None:
            left, top, right, bottom = box
            corners = np.array([inverse @ [x, y, 1] for x in (left, right) for y in (top, bottom)])
            bounds = [image.width, image.height]
            box = (*np.clip(corners.min(axis=0), 0, bounds), *np.clip(corners.max(axis=0), 0, bounds))
        return _ocr_box(box, image.width, image.height)

    recognized = []
    for line in lines:
        value, stack_count, exponent_count = edits.get(line.box, (line.text, 0, 0))
        words = positioned_math_words(line.words, value)
        recognized.append({"text": value, "bbox": source_box(line.box),
                           "source_words": [{"text": word, "bbox": source_box(box)}
                                            for word, box in words],
                           "math_repairs": (stack_count, exponent_count)})
    return recognized


def _try_math_ocr(image, recognized: list[dict], *, segmentation: str = "3", equations: bool = False,
                  angle: float = 0, flatten: bool = False) -> list[dict]:
    try:
        return _math_ocr(image, recognized, segmentation=segmentation, equations=equations, angle=angle,
                         **({"flatten": True} if flatten else {})) or []
    except (OSError, subprocess.SubprocessError, ParseError):
        return []


def _remap_ocr_lines(lines: list[dict], start: float, end: float) -> list[dict]:
    """Map horizontal coordinates from one physical page to the source spread."""
    def box_at(box):
        left, top, right, bottom = box
        return [round(start + left * (end - start) / 1000), top,
                round(start + right * (end - start) / 1000), bottom]

    return [{**line, "bbox": box_at(line["bbox"]), "source_words": [
        {**word, "bbox": box_at(word["bbox"])} for word in line.get("source_words", [])
    ]} for line in lines]


def _covered_ocr_lines(baseline: list[dict], detail: list[dict]) -> bool:
    def covered(box):
        x0, y0, x1, y1 = box
        return any(min(x1, c) - max(x0, a) >= .45 * (x1 - x0)
                   and min(y1, d) - max(y0, b) >= .42 * (y1 - y0)
                   for a, b, c, d in (item["bbox"] for item in detail))

    return sum(covered(item["bbox"]) for item in baseline) >= .87 * len(baseline)


def _exercise_numbers(lines):
    return {number for row in lines for number in re.findall(r"(?<![\w.,])([1-9]\d{2,4})\*?\.(?!\d)", row["text"])}


def _accept_spread_page(side, detail):
    if not detail or not _covered_ocr_lines(side, detail):
        return False
    before = _exercise_numbers(side)
    # A denser-looking re-read may have dropped whole answers. Exercise
    # labels provide independent anchors in addition to the line boxes.
    return len(before) < 5 or len(before & _exercise_numbers(detail)) >= .96 * len(before)


def _keep_uncovered_folios(side, detail):
    top, bottom = [], []
    for line in side:
        x0, y0, x1, y1 = line["bbox"]
        if (x1 - x0 <= 160 and y1 - y0 <= 40 and (y1 <= 90 or y0 >= 910)
                and _FRAMED_FOLIO.fullmatch(line["text"].strip())
                and not _covered_ocr_lines([line], detail)):
            (top if y1 <= 90 else bottom).append(line)
    return [*top, *detail, *bottom]


def _shadowed_prose_side(image, side, start, end, angle):
    baseline = [row for row in side if len(re.findall(r"[а-яёА-ЯЁ]{3,}", row["text"])) >= 3]
    if len(baseline) < 8:
        return []
    for segmentation in ("3", "4"):
        detail = _remap_ocr_lines(_try_math_ocr(image, baseline, segmentation=segmentation,
                                               angle=angle, flatten=True), start, end)
        if _accept_spread_page(baseline, detail):
            return detail
    return []


def _spread_angle(lines, height, width):
    slopes = []
    for line in lines:
        words = [word["bbox"] for word in line.get("source_words", []) if len(word["text"]) >= 2]
        if len(words) < 5:
            continue
        observations = [(b[3] - a[3]) / (b[0] - a[0]) for a in words for b in words if b[0] - a[0] >= 120]
        if len(observations) >= 4:
            slopes.append(median(observations))
    if len(slopes) < 6:
        return 0
    center = median(slopes)
    angle = float(np.degrees(np.arctan(center * height / width)))
    return angle if .55 <= abs(angle) <= 5 and sum(
        abs(slope - center) < .025 for slope in slopes
    ) >= .65 * len(slopes) else 0


def _math_spread(path, page, region, lines, cut, *, equations=True, image_shape=None):
    source = region or NormalizedRect(0, 0, 1, 1)
    width = source.x1 - source.x0
    recognized = []
    improved = 0
    for start, end in ((0, cut), (cut, 1000)):
        side = [row for row in lines if start <= row["bbox"][0] and row["bbox"][2] <= end]
        clip = NormalizedRect(source.x0 + width * start / 1000, source.y0,
                              source.x0 + width * end / 1000, source.y1)
        image = _ocr_image(path, page, clip, 3400, 7, scale_to_clip=True)
        angle = _spread_angle(side, *image_shape) if image_shape is not None else 0
        skew = {"angle": angle} if angle else {}
        detail = _remap_ocr_lines(_try_math_ocr(image, side, equations=equations, **skew), start, end)
        if not _accept_spread_page(side, detail):
            uniform = _try_math_ocr(image, side, segmentation="6" if equations else "4", equations=equations, **skew)
            detail = _remap_ocr_lines(uniform, start, end)
        if angle and not _accept_spread_page(side, detail):
            detail = _remap_ocr_lines(_try_math_ocr(image, side, equations=equations), start, end)
        accepted = _accept_spread_page(side, detail)
        if not accepted and not equations and image_shape is not None:
            detail = _shadowed_prose_side(image, side, start, end, angle)
            accepted = bool(detail)
        if accepted:
            recognized.extend(_keep_uncovered_folios(side, detail))
            improved += 1
        else:
            recognized.extend(side)
    return recognized, improved


def _tesseract(path: str, page: int, region=None, *, vision: LocalVision | None = None,
               anchors: set[str] | None = None) -> tuple[str, dict]:
    localized = anchors is not None
    image = (_ocr_image(path, page, region, 1500, 6, scale_to_clip=True) if localized else
             _ocr_image(path, page, region, 2500, 3.4))
    raw = image.samples
    # Check the darkest byte across all channels (in C via min) so faint scans
    # or thin strokes between stride-4 offsets are never dropped as blank.
    ink = bool(raw) and min(raw) < 224
    png = image.tobytes("png")
    details = {"image_sha256": hashlib.sha256(png).hexdigest(), "width": image.width, "height": image.height,
               "backend": "tesseract", "language": "rus+eng"}
    if region is not None:
        details["region"] = [region.x0, region.y0, region.x1, region.y1]
    if localized:
        details["localized"] = True
    if not ink:
        details["status"] = "blank"
        return "", details
    if anchors == set():
        return "", {**details, "status": "unreadable", "reason": "NO_TEXT_ANCHOR"}
    try:
        result = subprocess.run(["tesseract", "stdin", "stdout", "-l", "rus+eng", "--psm",
                                 "6" if localized else "3", "tsv"],
                                input=png, capture_output=True, timeout=90, check=True,
                                env={**os.environ, "OMP_THREAD_LIMIT": "1"})
    except OSError as exc:
        return "", {**details, "status": "unavailable", "error": type(exc).__name__}
    except (subprocess.TimeoutExpired, subprocess.CalledProcessError) as exc:
        return "", {**details, "status": "error", "error": type(exc).__name__}
    lines: dict[tuple, list[dict]] = defaultdict(list)
    for row in csv.DictReader(io.StringIO(result.stdout.decode("utf-8")), delimiter="\t",
                              quoting=csv.QUOTE_NONE):
        if row.get("level") == "5" and (row.get("text") or "").strip():
            lines[tuple(row[key] for key in ("block_num", "par_num", "line_num"))].append(row)
    recognized = []
    for entries in lines.values():
        boxes = [(int(row["left"]), int(row["top"]), int(row["width"]), int(row["height"])) for row in entries]
        bounds = (min(box[0] for box in boxes), min(box[1] for box in boxes),
                  max(box[0] + box[2] for box in boxes), max(box[1] + box[3] for box in boxes))
        recognized.append({"text": " ".join(row["text"] for row in entries),
                           "bbox": _ocr_box(bounds, image.width, image.height),
                           "source_words": [{"text": row["text"],
                                             "bbox": _ocr_box((x, y, x + w, y + h), image.width, image.height)}
                                            for row, (x, y, w, h) in zip(entries, boxes, strict=True)]})
    if localized:
        # A crop has no page gutter, binding or page-scale table coordinates.
        tokens = {token for line in recognized for token in re.findall(r"[^\W_]{2,}", line["text"].casefold())}
        if not (tokens & anchors):
            return "", {**details, "status": "unreadable", "reason": "TEXT_ANCHOR_NOT_FOUND"}
        details["status"] = "recognized" if recognized else "unreadable"
        details["raw_lines"] = recognized
        return "\n".join(json.dumps(line, ensure_ascii=False) for line in recognized), details
    gray = np.frombuffer(raw, dtype=np.uint8).reshape(image.height, image.width)
    binding = shadowed_binding(recognized, gray)
    if binding is not None:
        cut, recognized = binding
        details["binding_cut"] = cut
    else:
        cut = None
    math_layout = has_math_layout(recognized)
    if math_layout:
        local_math = {tuple(line["bbox"]): line for line in _try_math_ocr(image, recognized)
                      if any(line["math_repairs"])}
        recognized = [local_math.get(tuple(line["bbox"]), line) for line in recognized]
        if cut is None:
            cut = spread_gutter(recognized, image.width, image.height)
        merged, improved = (_math_spread(path, page, region, recognized, cut,
                                        image_shape=gray.shape if binding else None)
                            if cut is not None else ([], 0))
        if improved:
            details["math_spread_pages"] = improved
        if improved < 2:
            retry_image = _ocr_image(path, page, region, 3900, 5.5)
            detailed = _try_math_ocr(retry_image, recognized)
            fallback = merge_math_lines(recognized, detailed)
            if improved:
                # Restore the detailed symbols on the side that fell back
                # to the first pass without replacing the other side.
                by_line = {id(line): new for line, new in zip(recognized, fallback, strict=True)}
                merged = [by_line.get(id(line), line) for line in merged]
            else:
                merged = fallback
            if detailed:
                details["math_detail_width"] = retry_image.width
            enriched = {id(new) for old, new in zip(recognized, fallback, strict=True) if new is not old}
            details["math_detail_lines"] = sum(id(line) in enriched for line in merged)
        counts = [line.pop("math_repairs", (0, 0)) for line in merged]
        details["math_repairs"] = {"fractions": sum(n for n, _ in counts), "powers": sum(m for _, m in counts)}
        recognized = merged
        if cut is not None:
            raster = _ocr_image(path, page, region, 3900, 5.5)
            gray = np.frombuffer(raster.samples, dtype=np.uint8).reshape(raster.height, raster.width)
            split = []
            for side in ([line for line in recognized if line["bbox"][2] <= cut],
                         [line for line in recognized if line["bbox"][0] >= cut]):
                remove_edge_strokes(side)
                split.append(side)
            details["printed_marks"] = sum(restore_printed_math(gray, side, read_digit=_read_raised_digit)
                                           for side in split)
            if vision:
                details["vision"] = reread_spread(gray, [line for side in split for line in side], vision)
            for side in split:
                if sum(bool(re.search(r"[а-яё]{4,}", line["text"], re.I)) for line in side) >= 4:
                    mark_exercise_lines(side)
                    for line in side:
                        line["exercise_layout"] = True
            recognized = [line for side in split for line in side] + [
                line for line in recognized if line["bbox"][0] < cut < line["bbox"][2]]
    elif binding is not None:
        recognized, improved = _math_spread(path, page, region, recognized, cut,
                                             equations=False, image_shape=gray.shape)
        details["binding_ocr_pages"] = improved
        for line in recognized:
            line.pop("math_repairs", None)
    detail = None

    def render_symbol_detail():
        nonlocal detail
        if detail is None:
            size = max(3400, round(1.25 * max(image.width, image.height)))
            raster = _ocr_image(path, page, region, size, 8)
            detail = np.frombuffer(raster.samples, dtype=np.uint8).reshape(raster.height, raster.width)
        return detail

    if repaired := restore_scan_symbols(gray, recognized, render_detail=render_symbol_detail):
        details["verified_symbols"] = repaired
    if repaired := restore_scan_indices(gray, recognized, render_detail=render_symbol_detail):
        details["verified_indices"] = repaired
    if unread := locate_unread_indices(gray, recognized, _read_raised_digit, render_detail=render_symbol_detail):
        details["unread_indices"] = unread
    if binding is not None and not math_layout:
        frame = region or NormalizedRect(0, 0, 1, 1)

        def render_binding_word(box):
            a, b, c, d = (coord / 1000 for coord in box)
            clip = NormalizedRect(frame.x0 + a * (frame.x1 - frame.x0), frame.y0 + b * (frame.y1 - frame.y0),
                                  frame.x0 + c * (frame.x1 - frame.x0), frame.y0 + d * (frame.y1 - frame.y0))
            image = _ocr_image(path, page, clip, 500, 8, scale_to_clip=True)
            return np.frombuffer(image.samples, dtype=np.uint8).reshape(image.height, image.width)

        if repaired := restore_binding_ends(recognized, cut, render_binding_word):
            details["verified_binding_word_ends"] = repaired
        if repaired := restore_cropped_prose(recognized, cut, render_binding_word):
            details["verified_cropped_prose"] = repaired
    if not math_layout and (repaired := restore_scan_prose(recognized, render_symbol_detail)):
        details["verified_prose_words"] = repaired
    if not math_layout and (repaired := restore_prose_marks(recognized, render_symbol_detail)):
        details["verified_prose_marks"] = repaired
    if not math_layout and (repaired := restore_scan_coordinates(recognized, render_symbol_detail)):
        details["verified_coordinate_notation"] = repaired
    if any("=" in line["text"] for line in recognized):
        attempts = []
        recognized = reread_display_groups(render_symbol_detail, recognized, cut, _read_display, attempts)
        if attempts:
            details["display_ocr_attempts"] = attempts
    details["status"] = "recognized" if recognized else "unreadable"
    details["raw_lines"] = recognized
    return "\n".join(json.dumps(line, ensure_ascii=False) for line in recognized), details


class CorpusOCR(OCRAnalyzer):
    """Use the existing OCR-to-KRM writer with a local OCR provider."""

    def __init__(self, vision: LocalVision | None = None, *, has_native_text: bool = False):
        super().__init__()
        self.vision = vision
        self.has_native_text = has_native_text
        self.unreadable_regions = []

    def run(self, doc, rg, kg, context=None):
        path = resolve_source_path(doc)
        if not path:
            raise ValueError("SOURCE_VIEW_MISSING")
        attempts = []
        for parent in [node for node in walk(doc) if isinstance(node, ContainerUnit)]:
            for node in list(parent.children):
                if node.is_tombstoned or not _needs_ocr(node) or page_of(node) is None:
                    continue
                index = page_of(node)
                region = getattr(node.visual_layout, "bounding_box", None)
                original = _node_text(node)[1]
                localized = self.has_native_text and region is not None and damaged_text(original)
                options = {"vision": self.vision} if self.vision else {}
                if localized:
                    options["anchors"] = set(re.findall(r"[^\W_]{2,}", original.casefold()))
                reply, details = _tesseract(path, index, region, **options)
                attempts.append(details)
                if localized and details["status"] in {"blank", "unreadable"}:
                    details["source_krm_id"] = node.id
                    self.unreadable_regions.append(node)
                    node.is_tombstoned = True
                elif details["status"] == "blank":
                    node.is_tombstoned = True
                elif reply:
                    uri = doc.source_uri or ""
                    regions = None if localized else spread_regions(
                        details["raw_lines"], details["width"], details["height"], binding=details.get("binding_cut"))
                    if not regions or not self._replace_spread(node, parent, regions, uri):
                        if not self._replace_positioned(node, parent, details["raw_lines"], uri):
                            doc.metadata["ocr_missing_pages"] = [index + 1]
                else:
                    doc.metadata["ocr_missing_pages"] = [index + 1]
        if attempts:
            doc.metadata["corpus_ocr_attempts"] = attempts

    def _replace_positioned(self, node, parent, lines, uri):
        at = parent.children.index(node)
        reply = "\n".join(json.dumps(line, ensure_ascii=False) for line in lines)
        if not self._replace(node, parent, reply, uri):
            return False
        region = getattr(getattr(node, "visual_layout", None), "bounding_box", None) or NormalizedRect(0, 0, 1, 1)

        def coords(box):
            return (box.x0, box.y0, box.x1, box.y1)

        by_line = {(line["text"], coords(_rect_from(line["bbox"], region))): line for line in lines}
        masthead = _standard_masthead(lines)
        for block in parent.children[at:parent.children.index(node)]:
            display = []
            for inline in block.inlines:
                box = inline.visual_layout.bounding_box
                line = by_line.get((inline.spans[0].text, coords(box)), {})
                display.append(line.get("isolated_display", False))
                words = line.get("source_words", [])
                if words:
                    positioned = []
                    for source_word in words:
                        word = {**source_word, "bbox": list(coords(_rect_from(source_word["bbox"], region)))}
                        if audit := word.get("ocr_unread_index"):
                            word["ocr_unread_index"] = {**audit, "glyphs": [
                                {**glyph, "bbox": list(coords(_rect_from(glyph["bbox"], region)))}
                                for glyph in audit["glyphs"]
                            ]}
                        positioned.append(word)
                    inline.metadata["source_words"] = positioned
                if line.get("exercise_layout"):
                    inline.metadata["exercise_layout"] = True
                if masthead and line and masthead[0] <= line["bbox"][1] < masthead[1]:
                    block.metadata["scan_masthead"] = True
            if display and all(display):
                block.metadata["scan_display_math"] = True
        return True

    def _replace_spread(self, node, parent, regions, uri: str) -> bool:
        # Keep physically separate text flows apart during table detection.
        # The page and all line coordinates still refer to the original scan.
        flows = []
        for index, lines in enumerate(regions):
            placeholder = copy(node)
            placeholder.metadata = dict(node.metadata or {})
            flow = ContainerUnit(id=derive_composite_id("ocr-flow", node.id, str(index)),
                                 metadata={"ocr_spread_flow": True, "ocr_math_flow": has_math_layout(lines)},
                                 children=[placeholder])
            if not self._replace_positioned(placeholder, flow, lines, uri):
                return False
            flow.children.remove(placeholder)
            flows.append(flow)
        at = parent.children.index(node)
        parent.children[at:at] = flows
        node.is_tombstoned = True
        node.metadata = {**(node.metadata or {}), "tombstone_reason": "replaced_by_ocr"}
        node.metadata.pop("needs_ocr", None)
        return True


class CorpusCaptionedTables(BaseAnalyzer):
    def __init__(self, numeric_vision: LocalVision | None = None):
        super().__init__(AnalyzerManifest(
            name="CorpusCaptionedTables", version="1.0.0", description="Recover ruled scan grids",
            depends_on=["OCRAnalyzer"],
            krm_permissions={KRMPermission.READ, KRMPermission.INSERT,
                             KRMPermission.MUTATE_ATTRIBUTES, KRMPermission.TOMBSTONE},
        ))
        self.numeric_vision = numeric_vision

    def run(self, doc, rg, kg, context=None):
        attempts = [attempt for attempt in doc.metadata.get("corpus_ocr_attempts", [])
                    if attempt.get("raw_lines") and not attempt.get("localized")]
        if not attempts:
            return
        path = resolve_source_path(doc)
        if not path:
            return
        with fitz.open(path) as source:
            size = source[0].rect.width, source[0].rect.height
        captioned = any(is_scan_table_caption(line["text"]) for attempt in attempts for line in attempt["raw_lines"])
        if captioned:
            raster = _ocr_image(path, 0, None, 1080, 3)
            gray = np.frombuffer(raster.samples, dtype=np.uint8).reshape(raster.height, raster.width)
            recover_captioned_tables(doc, gray, size)
        else:
            raster = _ocr_image(path, 0, None, 3000, 5)
            gray = np.frombuffer(raster.samples, dtype=np.uint8).reshape(raster.height, raster.width)
            binding = next((attempt["binding_cut"] for attempt in attempts if attempt.get("binding_cut")), None)

            def scan_label(box):
                tile = _ocr_image(path, 0, box, 420, 8, scale_to_clip=True)
                return np.frombuffer(tile.samples, dtype=np.uint8).reshape(tile.height, tile.width)

            attempts[0]["numeric_grids"] = recover_numeric_grids(
                doc, gray, size, binding, vision=self.numeric_vision, scan_label=scan_label)


class CorpusScanFootnotes(BaseAnalyzer):
    def __init__(self, vision):
        super().__init__(AnalyzerManifest(
            name="CorpusScanFootnotes", version="1.0.0", description="Reread printed footnotes below scan tables",
            depends_on=["CorpusCaptionedTables"],
            krm_permissions={KRMPermission.READ, KRMPermission.INSERT,
                             KRMPermission.MUTATE_ATTRIBUTES, KRMPermission.TOMBSTONE},
        ))
        self.vision = vision

    def run(self, doc, rg, kg, context=None):
        if not self.vision or not doc.metadata.get("corpus_ocr_attempts") or not (path := resolve_source_path(doc)):
            return
        for container in [node for node in walk(doc) if isinstance(node, ContainerUnit) and not node.is_tombstoned]:
            table = max((node for node in container.children
                         if isinstance(node, TableBlock) and not node.is_tombstoned and node.visual_layout
                         and node.visual_layout.bounding_box), key=lambda node: node.visual_layout.bounding_box.y1,
                        default=None)
            if table and .70 <= table.visual_layout.bounding_box.y1 <= .91:
                self._recover(path, container, table)

    def _recover(self, path, container, block_table):
        table = block_table.visual_layout.bounding_box
        table_text = " ".join(block_text(part) for row in block_table.grid for cell in row for part in cell.content)
        lines, rules = [], []
        for block in container.children:
            if not isinstance(block, (UnknownBlock, ParagraphBlock)) or block.is_tombstoned:
                continue
            for inline in block.inlines:
                box = inline.visual_layout and inline.visual_layout.bounding_box
                if box and table.y1 + .017 <= box.y0 and table.x0 - .015 <= box.x0 and box.x1 <= table.x1 + .017:
                    lines.append({"block": block, "inline": inline, "box": box,
                                  "text": "".join(span.text for span in inline.spans)})
                elif (box and table.y1 < box.y0 <= table.y1 + .030
                      and table.x0 - .005 <= box.x0 < table.x0 + .06 * (table.x1 - table.x0)
                      and box.x1 - box.x0 < .26 * (table.x1 - table.x0)):
                    rules.append({"block": block, "inline": inline, "box": box})
        groups = footnote_groups(lines)
        if not groups:
            return
        rule = NormalizedRect(max(0, table.x0 - .008), table.y1 + .003,
                              min(1, table.x1 + .008), groups[0][0]["box"].y0 + .003)
        if not has_footnote_rule(self._raster(path, rule)):
            return
        for line in rules:
            box = line["box"]
            if box.y1 <= groups[0][0]["box"].y0 + .003:
                region = NormalizedRect(max(0, box.x0 - .003), box.y0 - .003,
                                        min(1, box.x1 + .003), min(1, box.y1 + .002))
                if is_rule_only(self._raster(path, region)):
                    self._drop_lines([line])
        for index, group in enumerate(groups, 1):
            geometry = [line["box"] for line in group]
            region = self._bounds(geometry)
            crop = NormalizedRect(max(0, region.x0 - .005), max(0, region.y0 - .006),
                                  min(1, region.x1 + .005), min(1, region.y1 + .005))
            raster = self._raster(path, crop)
            value = read_footnote(raster, self.vision, index)
            if value and value.startswith(f"{index}) "):
                value = self._refine(value, group, crop, raster, table_text)
                self._replace(container, group, region, value)

    @staticmethod
    def _refine(value, group, crop, gray, table_text):
        lines = [(line["inline"].metadata or {}).get("source_words") for line in group]
        if not all(lines):
            return value
        starts, words = set(), []
        for row in lines:
            starts.add(len(words))
            words.extend(row)
        height, width = gray.shape

        def tile(word, index):
            a, b, c, d = word["bbox"]
            x0, x1 = (round(width * (x - crop.x0) / (crop.x1 - crop.x0))
                      for x in (a - (.007 if index in starts else .002), c + .001))
            y0, y1 = (round(height * (y - crop.y0) / (crop.y1 - crop.y0)) for y in (b - .004, d + .003))
            return gray[max(0, y0):y1, max(0, x0):x1]

        return refine_note_words(value, words, tile, table_text)

    @staticmethod
    def _raster(path, region):
        raster = _ocr_image(path, 0, region, 2600, 8, scale_to_clip=True)
        return np.frombuffer(raster.samples, dtype=np.uint8).reshape(raster.height, raster.width)

    @staticmethod
    def _bounds(boxes):
        return NormalizedRect(min(box.x0 for box in boxes), min(box.y0 for box in boxes),
                              max(box.x1 for box in boxes), max(box.y1 for box in boxes))

    def _replace(self, container, group, region, value):
        first = group[0]["block"]
        layout = VisualLayout(region, page_or_screen_index=0)
        metadata = {"extraction_method": "scan_footnote_ocr"}
        source_words = (group[0]["inline"].metadata or {}).get("source_words")
        if marker := positioned_marker(value, source_words):
            metadata["scan_footnote_marker"] = marker
        note = ParagraphBlock(id=derive_composite_id("scan-footnote", first.id, str(region.y0)),
                              parent_container_id=container.id, provenance_info=first.provenance_info,
                              inlines=[TextLineInline(spans=[StyledTextSpan(text=value)], visual_layout=layout)],
                              visual_layout=layout, metadata=metadata)
        container.children.insert(container.children.index(first), note)
        self._drop_lines(group)

    def _drop_lines(self, lines):
        for line in lines:
            block, inline = line["block"], line["inline"]
            block.inlines = [item for item in block.inlines if item is not inline]
            if block.inlines:
                boxes = [item.visual_layout.bounding_box for item in block.inlines if item.visual_layout]
                if boxes and block.visual_layout:
                    block.visual_layout.bounding_box = self._bounds(boxes)
            else:
                block.is_tombstoned = True


def _caption_lines(path, region):
    raster = _ocr_image(path, 0, region, 1600, 8, scale_to_clip=True)
    try:
        lines = _tesseract_hocr(raster.tobytes("png"), "rus+eng", "11", 8)
    except (OSError, subprocess.SubprocessError, ParseError):
        return []
    captions = []
    for line in lines:
        text = " ".join(value for value, _ in line.words)
        end = 0
        offsets = []
        for word, box in line.words:
            offsets.append((end, end + len(word), box))
            end += len(word) + 1
        for match in _FIGURE_NUMBER.finditer(text):
            boxes = [box for start, stop, box in offsets if start < match.end() and stop > match.start()]
            if not boxes or (match.start() and text[match.start() - 1].isalnum()):
                continue
            left, top = min(b[0] for b in boxes), min(b[1] for b in boxes)
            right, bottom = max(b[2] for b in boxes), max(b[3] for b in boxes)
            rect = _rect_from(_ocr_box((left, top, right, bottom), raster.width, raster.height), region)
            captions.append((match[0], match[1], rect))
    return sorted(captions, key=lambda item: item[2].x0)


class CorpusFigureCaptions(BaseAnalyzer):
    """Read omitted figure numbers in the narrow band below a scanned diagram."""

    def __init__(self, vision=None):
        super().__init__(AnalyzerManifest(
            name="CorpusFigureCaptions", version="1.0.0", description="Read scan figure captions",
            depends_on=["DiagramDetectorAnalyzer"],
            krm_permissions={KRMPermission.READ, KRMPermission.INSERT, KRMPermission.MUTATE_ATTRIBUTES},
        ))
        self.vision = vision

    def _read_scale(self, path, figure, box):
        if not self.vision or box.y1 - box.y0 < 4 * (box.x1 - box.x0):
            return
        raster = _ocr_image(path, 0, box, 2600, 8, scale_to_clip=True)
        gray = np.frombuffer(raster.samples, dtype=np.uint8).reshape(raster.height, raster.width)
        if not (scale := read_paired_scale(gray, self.vision)):
            return
        readings, caption_top = scale
        value, confidence = read_crop(gray[caption_top:], mode=6, language="rus+eng")
        if confidence < 75 or not _FIGURE_NUMBER.match(value):
            return
        text = " ".join(cell for row in readings for cell in row) + "\n" + value
        figure.metadata["scan_figure_text"] = text
        if not figure.alt_text:
            figure.alt_text = text

    def run(self, doc, rg, kg, context=None):
        if not any(attempt.get("raw_lines") for attempt in doc.metadata.get("corpus_ocr_attempts", [])):
            return
        path = resolve_source_path(doc)
        if not path:
            return
        for container in [node for node in walk(doc) if isinstance(node, ContainerUnit) and not node.is_tombstoned]:
            for figure in list(container.children):
                if (not isinstance(figure, FigureBlock) or figure.is_tombstoned or not figure.visual_layout
                        or not (box := figure.visual_layout.bounding_box)):
                    continue
                self._read_scale(path, figure, box)
                if figure.caption_id or box.x1 - box.x0 < .085 or box.y1 >= .96:
                    continue
                top = max(box.y0, box.y1 - .005)
                bottom = min(.995, box.y1 + .057)
                left, right = max(0, box.x0 - .012), min(1, box.x1 + .012)
                existing = [child for child in container.children if isinstance(child, (ParagraphBlock, UnknownBlock,
                                                                                            CaptionBlock))
                            and not child.is_tombstoned and child.visual_layout
                            and (other := child.visual_layout.bounding_box)
                            and left < other.x1 and right > other.x0 and top < other.y1 and bottom > other.y0]
                known = {match[1] for node in existing
                         for match in _FIGURE_NUMBER.finditer(block_text(node) or getattr(node, "caption_text", ""))}
                # Captions must sit outside body text below the diagram.
                bottom = min([bottom, *(node.visual_layout.bounding_box.y0 for node in existing
                                        if node.visual_layout.bounding_box.y0 > top
                                        and len(block_text(node)) > 23
                                        and not _FIGURE_NUMBER.search(block_text(node)))])
                if bottom - top < .013:
                    continue
                at = container.children.index(figure) + 1
                for value, number, rect in _caption_lines(path, NormalizedRect(left, top, right, bottom)):
                    if number in known:
                        continue
                    caption = CaptionBlock(
                        id=derive_composite_id("scan-figure-caption", figure.id, number),
                        parent_container_id=container.id, caption_text=value, label_number=number,
                        target_block_id=figure.id, target_type="figure",
                        provenance_info=figure.provenance_info, visual_layout=VisualLayout(rect, page_or_screen_index=0),
                        metadata={"extraction_method": "scan_caption_ocr"},
                    )
                    container.children.insert(at, caption)
                    if figure.caption_id is None:
                        figure.caption_id = caption.id
                    known.add(number)
                    at += 1


def _ruled_table_text(table, lines: list, masks: list[fitz.Rect]) -> list[list[str | None]]:
    def inside(point, bbox):
        x, y = point
        return bbox[0] <= x < bbox[2] and bbox[1] <= y < bbox[3]

    if not any(mask.intersects(table.bbox) for mask in masks):
        return table.extract()

    def cell_text(cell):
        parts = ["".join(value for point, value in line if inside(point, cell)).strip() for line in lines]
        return "\n".join(part for part in parts if part)

    return [[cell_text(cell) if cell is not None else None for cell in row.cells] for row in table.rows]


def _table_splits_labels(table, words: list[tuple]) -> bool:
    cuts: Counter[float] = Counter()
    supported = set()
    for row in table.rows:
        positioned = [(x0, x1) for x0, y0, x1, y1 in words if row.bbox[1] <= (y0 + y1) / 2 < row.bbox[3]]
        for left, right in zip(row.cells, row.cells[1:]):
            if left is None or right is None or abs(left[2] - right[0]) > .5:
                continue
            edge = left[2]
            key = round(edge, 1)
            if any(x0 + 1 < edge < x1 - 1 for x0, x1 in positioned):
                cuts[key] += 1
            elif (any(left[0] <= (x0 + x1) / 2 < edge for x0, x1 in positioned)
                  and any(edge <= (x0 + x1) / 2 < right[2] for x0, x1 in positioned)):
                supported.add(key)
    return any(count >= 2 and edge not in supported for edge, count in cuts.items())


class CorpusRuledTables(BaseAnalyzer):
    """Recover simple native ruled grids that the KRM table analyzer left as prose."""

    def __init__(self):
        super().__init__(AnalyzerManifest(
            name="CorpusRuledTables", version="1.0.0", description="Recover ruled PDF grids",
            depends_on=["TableDetectorAnalyzer"],
            krm_permissions={KRMPermission.READ, KRMPermission.INSERT,
                             KRMPermission.MUTATE_ATTRIBUTES, KRMPermission.TOMBSTONE},
        ))

    def run(self, doc, rg, kg, context=None):
        path = resolve_source_path(doc)
        if not path:
            return
        with fitz.open(path) as view:
            page = view[0]
            existing = [node.visual_layout.bounding_box for node in walk(doc)
                        if isinstance(node, TableBlock) and node.visual_layout and not node.is_tombstoned]
            text_lines, masks = [], []
            if graphics := drawing_fonts(page):
                # The table extractor can see glyphs from a clipped drawing
                # even when PyMuPDF omits them from the raw text dictionary.
                masks = [fitz.Rect(span["bbox"]) for span in page.get_texttrace() if span["font"] in graphics]
                flags = fitz.TEXT_PRESERVE_LIGATURES | fitz.TEXT_PRESERVE_WHITESPACE
                for block in page.get_text("rawdict", flags=flags, sort=True)["blocks"]:
                    for line in block.get("lines", ()):
                        kept = []
                        for span in line["spans"]:
                            if span["font"] in graphics:
                                continue
                            for char in span["chars"]:
                                x0, y0, x1, y1 = char["bbox"]
                                point = ((x0 + x1) / 2, (y0 + y1) / 2)
                                kept.append((point, char["c"]))
                        if kept:
                            text_lines.append(kept)

            def normalized(box):
                values = [max(0.0, min(1.0, coordinate / size))
                          for coordinate, size in zip(box, (page.rect.width, page.rect.height) * 2, strict=True)]
                return NormalizedRect(*values)

            tables = page.find_tables(strategy="lines_strict").tables
            if not tables:
                return
            words = [word[:4] for word in page.get_text("words")
                     if not damaged_text(word[4]) and any(char.isalnum() for char in word[4])]
            for table in tables:
                if _table_splits_labels(table, words):
                    continue
                values = _ruled_table_text(table, text_lines, masks)
                if table.row_count < 2 or table.col_count < 2 or sum(bool(text) for row in values for text in row) < 4:
                    continue
                bounds = normalized(table.bbox)
                if any(box.x0 < bounds.x1 and box.x1 > bounds.x0 and box.y0 < bounds.y1 and box.y1 > bounds.y0
                       for box in existing):
                    continue
                root = doc.root_containers[0]
                covered = []
                for container in (node for node in walk(doc) if isinstance(node, ContainerUnit)):
                    for node in container.children:
                        rect = getattr(getattr(node, "visual_layout", None), "bounding_box", None)
                        if (isinstance(node, (ParagraphBlock, UnknownBlock)) and not node.is_tombstoned and rect
                                and bounds.x0 <= rect.x0 <= rect.x1 <= bounds.x1
                                and bounds.y0 <= rect.y0 <= rect.y1 <= bounds.y1):
                            covered.append((container, node))
                if not covered:
                    continue
                parent, first = covered[0]
                grid = []
                for row, content in zip(table.rows, values, strict=True):
                    cells = []
                    for cell, text in zip(row.cells, content, strict=True):
                        if cell is not None:
                            layout = VisualLayout(normalized(cell))
                            cells.append(TableCell(visual_layout=layout, content=[
                                ParagraphBlock(inlines=[TextLineInline(spans=[StyledTextSpan(text=text or "")])]),
                            ]))
                    grid.append(cells)
                block = TableBlock(
                    id=derive_source_id("corpus-ruled-table", doc.source_uri, 0, bounds, repr(values)),
                    parent_container_id=parent.id or root.id, visual_layout=VisualLayout(bounds),
                    row_count=table.row_count, column_count=table.col_count, grid=grid,
                    metadata={"extraction_method": "pdf_vector_table"},
                )
                parent.children.insert(parent.children.index(first), block)
                for _, node in covered:
                    node.is_tombstoned = True
                    node.metadata = {**(node.metadata or {}), "tombstone_reason": "merged_into_ruled_table"}


def _node_text(node) -> tuple[str, str]:
    if isinstance(node, ContainerUnit):
        if node.semantic_type != DOCUMENT_CONTAINER and node.visual_layout and node.visual_layout.bounding_box:
            return "heading", node.title or ""
        return "container", ""
    if isinstance(node, FormulaBlock):
        metadata = node.metadata or {}
        numbered = metadata.get("extraction_method") == "pdf_numbered_math"
        suffix = f"   ({node.formula_number})" if numbered and node.formula_number else ""
        reading = metadata.get("pdf_formula_reading") if not node.formula_number else None
        return "formula", (reading or node.latex_expression) + suffix
    if isinstance(node, TableBlock):
        if (node.metadata or {}).get("extraction_method") == "scan_ruled_table" and all(
            isinstance(cell.metadata.get("grid_col"), int) and 0 <= cell.metadata["grid_col"] < node.column_count
            for row in node.grid for cell in row
        ):
            rows = []
            for row in node.grid:
                columns = [""] * node.column_count
                for cell in row:
                    columns[cell.metadata["grid_col"]] = " ".join(block_text(part) for part in cell.content)
                rows.append("\t".join(columns))
            return "table", "\n".join(rows)
        return "table", "\n".join("\t".join(
            " ".join(block_text(part) for part in cell.content) for cell in row
        ) for row in node.grid)
    if isinstance(node, CodeBlock):
        return "code", node.code_text
    if isinstance(node, FootnoteBlock):
        return "prose", " ".join(part for part in (node.marker, node.text) if part)
    if isinstance(node, FigureBlock):
        return "visual", ""
    if isinstance(node, EphemeraBlock):
        return "ephemera", node.repeated_text
    if isinstance(node, BlankPageBlock):
        return "blank", ""
    if isinstance(node, CaptionBlock):
        return "caption", "\n".join(lines(node)) or getattr(node, "caption_text", "")
    if isinstance(node, (ParagraphBlock, UnknownBlock)):
        raw = "\n".join(lines(node))
        designation = (node.metadata or {}).get("semantic_decorator")
        if designation in {"definition", "theorem", "proof", "example", "remark"}:
            return designation, raw
        for role, pattern in (
            ("exercise", r"упражнение|вставьте|исправьте"),
            ("problem", r"задача|условие"),
            ("answer", r"ответ|ответы"),
            ("solution", r"решение"),
            ("rule", r"правило"),
        ):
            if re.match(r"^\s*(?:" + pattern + r")\b", raw, re.I):
                return role, raw
        return "prose", raw
    return "structure", ""


def _source_bbox(node) -> list[int] | None:
    rect = getattr(getattr(node, "visual_layout", None), "bounding_box", None)
    return [round(value * 1_000_000) for value in (rect.x0, rect.y0, rect.x1, rect.y1)] if rect else None


def _table_cell(cell):
    metadata = cell.metadata or {}
    return {"row_span": cell.row_span, "column_span": cell.col_span,
            "text": " ".join(block_text(part) for part in cell.content), "bbox": _source_bbox(cell),
            **{key: metadata[key] for key in ("grid_row", "grid_col", "ocr_reread", "ocr_lines", "ocr_unread",
                                               "positioned_label_lines")
               if key in metadata}}


def _reading_nodes(doc, graph):
    reading = dict.fromkeys(key for head in graph.heads() for key in graph.get_sequence(head))
    ranks = {key: ordinal for ordinal, key in enumerate(reading)}
    unmapped = len(ranks)
    nodes = list(walk(doc))
    # A list or callout occupies one position in the reading graph. Preserve
    # that position for the paragraphs exported from inside it.
    for node in nodes:
        if node.id in reading:
            for descendant in walk(node):
                ranks.setdefault(descendant.id, ranks[node.id])
    return sorted(nodes, key=lambda node: ranks.get(node.id, unmapped))


def _positioned_line_geometry(node) -> list[dict]:
    rows = []
    for inline in node.inlines:
        layout = inline.visual_layout
        if not layout or not layout.bounding_box:
            continue
        box = layout.bounding_box
        words = (inline.metadata or {}).get("source_words") or []
        rows.append({"bbox": [box.x0, box.y0, box.x1, box.y1],
                     "text": positioned_text(words) if words else "".join(span.text for span in inline.spans),
                     "source_words": words})
        if (inline.metadata or {}).get("exercise_layout"):
            rows[-1]["exercise_layout"] = True
    return sorted(rows, key=lambda row: row["bbox"][1])


def extract_page(source: Path, fmt: str, sha: str, index: int, view: Path, serialize,
                 *, vision: LocalVision | None = None, numeric_vision: LocalVision | None = None) -> dict:
    transform = page_view(source, fmt, index, view)
    uri = f"urn:sha256:{sha}#page={index}"
    with view.open("rb") as stream:
        doc = PdfSourceAdapter().parse(stream, uri, {"max_pages": 1, "separate_positioned_runs": True,
                                                     "recover_pdf_glyphs": fmt == "pdf"})
    if fmt == "pdf":
        with fitz.open(view) as pdf:
            page = pdf[0]
            restore_native_diagrams(doc, page, uri)
            restore_shaded_tables(doc, page, uri)
            restore_numbered_displays(doc, page, uri)
    if fmt == "djvu":
        root = doc.root_containers[0]
        image = _ocr_image(str(view), 0, None, 2400, 8)
        gray = np.frombuffer(image.samples, dtype=np.uint8).reshape(image.height, image.width)
        embedded = hidden_blocks(source, index, uri, root.id, gray)
        for block in embedded:
            for node in walk(block):
                if node.visual_layout:
                    node.visual_layout.page_or_screen_index = 0
        if embedded and all("\ufffd" not in block_text(block) for block in embedded):
            root.children = embedded
    has_native_text = False
    for node in walk(doc):
        if isinstance(node, UnknownBlock) or fmt == "pdf" and isinstance(node, CodeBlock):
            value = _node_text(node)[1]
            needs_ocr = (not value or damaged_text(value)) if fmt == "pdf" else (not value or "\ufffd" in value)
            if needs_ocr:
                node.metadata = {**(node.metadata or {}), "needs_ocr": True}
            elif fmt == "pdf" and any(char.isalnum() for char in value):
                has_native_text = True
    before = {node.id: _node_text(node)[1] for node in walk(doc)}
    spellings = native_pdf_spellings(before.values()) if fmt == "pdf" else set()
    corpus_ocr = CorpusOCR(vision, has_native_text=has_native_text)
    analyzers = [corpus_ocr if isinstance(analyzer, OCRAnalyzer) else analyzer
                 for analyzer in create_default_pipeline() if analyzer.manifest.name not in LOCAL_ANALYZERS_EXCLUDED]
    ocr = next(i for i, analyzer in enumerate(analyzers) if isinstance(analyzer, CorpusOCR))
    analyzers.insert(ocr + 1, CorpusCaptionedTables(numeric_vision))
    analyzers.insert(ocr + 2, CorpusScanFootnotes(vision))
    diagram = next(i for i, analyzer in enumerate(analyzers) if analyzer.manifest.name == "DiagramDetectorAnalyzer")
    analyzers.insert(diagram + 1, CorpusFigureCaptions(vision))
    if fmt == "pdf":
        analyzers.insert(-1, CorpusRuledTables())
        order = next(i for i, analyzer in enumerate(analyzers) if analyzer.manifest.name == "PageOrderAnalyzer")
        analyzers.insert(order, CorpusWordGrids())
    pipeline = PipelineRunner(analyzers)
    rg = ReadingGraph()
    with bound_page_source(uri, str(view)):
        pipeline.execute(doc, rg, KnowledgeGraph())
    if fmt == "pdf" and not doc.metadata.get("corpus_ocr_attempts"):
        with fitz.open(view) as pdf:
            retain_native_diagram_labels(doc, pdf[0])
    attempts = doc.metadata.get("corpus_ocr_attempts") or []
    blocked = bool(pipeline.failures or doc.metadata.get("ocr_missing_pages"))
    failure_reason = "OCR_UNREADABLE"
    if pipeline.failures:
        failure_reason = "ANALYZER_FAILED"
    elif any(attempt["status"] in {"unavailable", "error"} for attempt in attempts):
        failure_reason = "OCR_PROVIDER_FAILED"
    snapshot = digest([sha, index, "kae.corpus.krm.v2"])
    rows = []
    nodes = _reading_nodes(doc, rg)
    unreadable_ids = {node.id for node in corpus_ocr.unreadable_regions}
    markers = {node.content[0].id: node.marker for node in nodes
               if isinstance(node, ListItemBlock) and node.marker and node.content}
    table_children = {part.id for table in nodes if isinstance(table, TableBlock) and not table.is_tombstoned
                      for row in table.grid for cell in row for part in walk(cell)}
    structural = (ContainerUnit, ParagraphBlock, FootnoteBlock, UnknownBlock, CodeBlock, FormulaBlock,
                  TableBlock, FigureBlock, EphemeraBlock, CaptionBlock, BlankPageBlock)
    for node in nodes:
        unreadable = node.id in unreadable_ids
        if not isinstance(node, structural) or (node.is_tombstoned and not unreadable) or node.id in table_children:
            continue
        role, text = _node_text(node)
        if marker := markers.get(node.id):
            text = f"{marker} {text}" if text else marker
        value = nfc(text or "")
        rect = getattr(getattr(node, "visual_layout", None), "bounding_box", None)
        line_geometry = (lines_of(node) if isinstance(node, (ParagraphBlock, UnknownBlock)) else [])
        if rect is None and line_geometry:
            rect = NormalizedRect(min(line.x0 for line, _ in line_geometry), min(line.y0 for line, _ in line_geometry),
                                  max(line.x1 for line, _ in line_geometry), max(line.y1 for line, _ in line_geometry))
        box = [round(getattr(rect, key) * 1_000_000) for key in ("x0", "y0", "x1", "y1")] if rect else None
        if role == "prose" and box and is_numbered_folio(value, box):
            role = "ephemera"
        if unreadable:
            reason = "DAMAGED_TEXT"
        elif not value or role in {"visual", "ephemera", "blank", "container", "structure"}:
            reason = {"visual": "VISUAL_ONLY", "ephemera": "EPHEMERA", "blank": "BLANK"}.get(role, "NO_TEXT")
        elif not box or not (box[0] < box[2] and box[1] < box[3]):
            reason = "SOURCE_GEOMETRY_MISSING"
        elif (fmt == "pdf" and damaged_text(value)) or "\ufffd" in value or "\x00" in value:
            reason = "DAMAGED_TEXT"
        elif _requires_figure(value):
            reason = "FIGURE_REQUIRED"
        elif blocked:
            reason = failure_reason
        else:
            reason = None
        if role in {"container", "structure"} and not box:
            continue
        positioned = (_positioned_line_geometry(node) if line_geometry else
                      (node.metadata or {}).get("positioned_ocr_lines", []))
        has_words = any(line["source_words"] for line in positioned)
        method = ("tesseract" if ((node.metadata or {}).get("ocr_source") or fmt == "pdf" and has_words) else
                  (node.metadata or {}).get("extraction_method", "pdf_text_layer" if fmt == "pdf" else "djvu_hidden_text"))
        source_lines = value
        if role == "caption":
            original = nfc(before.get(node.id, value))
            if normalize_block(original, soft_lines=True) == value:
                source_lines = original
        reading = join_native_pdf_wraps(source_lines, spellings) if (
            method == "pdf_text_layer" and role in {"prose", "caption", "definition", "theorem", "proof"}
        ) else value
        clean = normalize_block(reading, soft_lines=role not in {"table", "formula", "code", "exercise", "problem"})
        exercise_layout = any(line.get("exercise_layout") for line in positioned)
        if exercise_layout:
            if marker and not positioned[0]["text"].startswith(marker + " "):
                positioned[0]["text"] = f"{marker} {positioned[0]['text']}"
            clean = exercise_text([line["text"] for line in positioned])
        ref = {"source_sha256": sha, "snapshot_krm_id": snapshot, "krm_id": node.id,
               "page_index": index, "bbox": box,
               "source_span": [0, len(value)], "output_span": [0, len(clean)], "extraction_method": method}
        row = {
            "unit_id": digest(["kae.corpus.unit.v1", sha, index, box, value, clean, role]),
            "source_text": nfc(before.get(node.id, value)), "krm_text": value,
            "text": clean, "role": role, "refs": [ref], "review_state": "pending",
            "reason": reason,
            "line_geometry": [{"bbox": [box.x0, box.y0, box.x1, box.y1], "text": source_line}
                              for box, source_line in line_geometry],
            "transforms": [{"rule": "ocr_exercise_layout" if exercise_layout else
                            "pdf_verified_wrap" if method == "pdf_text_layer" and reading != source_lines else
                            "nfc_soft_lines" if value != clean else "nfc", "version": 1}],
        }
        if has_words:
            row["line_geometry"] = positioned
            if ((role == "prose" and _INLINE_ASSIGNMENT.search(value))
                    or any("ocr_unread_index" in word for line in positioned for word in line["source_words"])):
                row["review_flags"] = ["inline_math"]
        if isinstance(node, TableBlock):
            row["table"] = [[_table_cell(cell) for cell in line] for line in node.grid]
        if (number_box := (node.metadata or {}).get("formula_number_bbox")) is not None:
            row["formula_number_bbox"] = number_box
        if isinstance(node, FigureBlock):
            if reading := (node.metadata or {}).get("scan_figure_text"):
                row["figure_ocr"] = reading
            if reading := (node.metadata or {}).get("diagram_label_text"):
                row["diagram_label_text"] = reading
        if note_marker := (node.metadata or {}).get("scan_footnote_marker"):
            row["footnote_marker"] = {"text": note_marker["text"],
                                      "bbox": [round(coord * 1_000_000) for coord in note_marker["bbox"]]}
        rows.append(row)
    if fmt == "djvu" and not blocked:
        rows = join_scan_wraps(rows, gray, read_crop)
    count = sum(row["reason"] is None for row in rows)
    if blocked or (not count and unreadable_ids):
        status = "failed"
    elif count == 0 and (any(a["status"] == "blank" for a in attempts) or
                         not rows or all(row["reason"] in {"BLANK", "NO_TEXT"} for row in rows)):
        status = "blank"
    elif count == 0 and any(row["reason"] == "VISUAL_ONLY" for row in rows):
        status = "visual_only"
    elif count == 0:
        status = "quarantine"
    else:
        status = "partial" if count < len(rows) else "accepted"
    return {"page_index": index, "status": status, "transform": transform,
            "snapshot_krm_id": snapshot, "units": rows, "ocr": attempts, "failures": pipeline.failures,
            "krm": serialize(doc), "reading_graph": rg.to_json_dict()}
