"""
PDF Source Adapter for Knowledge Assembly Engine (KAE).

Implements PdfSourceAdapter according to RFC 0008 (docs/architecture/0008-adapters.md).

Uses PyMuPDF (fitz) for page-by-page extraction with mmap — safe for large files
under memory constraints (RPi5 / 3GB Docker).

Guarantees:
- VisualLayout with NormalizedRect bounding boxes for every block (RFC 0002)
- ProvenanceInfo with SHA-256 and extraction timestamp (RFC 0011)
- FigureBlock extraction for embedded images (RFC 0008)
- needs_ocr flag on pages without text layer (RFC 0008)
- No fitz types leak outside this module (RFC 0001 — Source Agnosticism)
- All errors wrapped as SourceAdapterParseError
"""

import hashlib
import os
from datetime import datetime, timezone
from statistics import median
from typing import Any, BinaryIO, Dict, List, Optional

import pymupdf as fitz  # type: ignore[import-untyped]

from src.adapters.base import (
    AdapterCapabilities,
    BaseSourceAdapter,
    SourceAdapterParseError,
)
from src.adapters._shared import fallback_title
from src.adapters.pdf_glyphs import native_math_line, text_blocks
from src.artifacts.store import sha256_file
from src.krm.identity import derive_source_id
from src.krm.models import (
    DOCUMENT_CONTAINER,
    CodeBlock,
    ContainerUnit,
    FigureBlock,
    InlineUnit,
    KnowledgeDocument,
    NormalizedRect,
    ProvenanceInfo,
    StyleDescriptor,
    StyledTextSpan,
    TextLineInline,
    UnknownBlock,
    VisualLayout,
)




MONOSPACE_FAMILIES = {"courier", "consolas", "mono", "source code", "fira code", "dejavu sans mono"}

INITIAL_CLASSIFICATION_CONFIDENCE = 0.5


def _extraction_confidence(text: str) -> float:
    if not text.strip():
        return 0.1
    stripped = text.strip()
    length = len(stripped)
    printable = sum(c.isprintable() for c in stripped)
    printable_ratio = printable / length if length else 0
    alpha_count = sum(c.isalpha() for c in stripped)
    alpha_ratio = alpha_count / length if length else 0
    base = 0.55
    if length >= 30:
        base += 0.20
    elif length >= 10:
        base += 0.10
    elif length < 3:
        base -= 0.10
    base += printable_ratio * 0.10
    if alpha_ratio > 0.5:
        base += 0.05
    elif alpha_ratio < 0.15:
        base -= 0.10
    return max(0.10, min(0.95, base))


def _norm_rect(bbox: Any, pw: float, ph: float) -> NormalizedRect:
    """Clamp a PyMuPDF bbox into the [0,1] page grid (RFC 0002 §inv3)."""
    x0, y0, x1, y1 = (bbox or (0, 0, pw, ph))[:4]
    c = lambda v, d: max(0.0, min(1.0, v / d))
    nx0, nx1 = sorted((c(x0, pw), c(x1, pw)))
    ny0, ny1 = sorted((c(y0, ph), c(y1, ph)))
    return NormalizedRect(x0=nx0, y0=ny0, x1=nx1, y1=ny1)


def _is_monospace(font_name: str) -> bool:
    lower = font_name.lower()
    return any(m in lower for m in MONOSPACE_FAMILIES)


def _code_insets(page):
    fills = [(drawing["rect"], drawing["fill"]) for drawing in page.get_drawings()
             if drawing["type"] == "f" and drawing.get("fill")
             and len(drawing["items"]) == 1 and drawing["items"][0][0] == "re"]
    return [(inner, outer.x0 + outer.x1 - inner.x1)
            for outer, color in fills for inner, inner_color in fills
            if color == inner_color and 1 <= inner.x0 - outer.x0 <= 36
            and inner.x0 <= outer.x0 + outer.x1 - inner.x1 < inner.x0 + 18
            and abs(inner.y0 - outer.y0) < .5 and abs(inner.y1 - outer.y1) < .5]


def _code_text(lines, insets):
    result = []
    for line in lines:
        spans = [span for span in line["spans"] if span["text"]]
        reading = "".join(span["text"] for span in spans).rstrip()
        if reading and insets and "origin" in spans[0] and line.get("dir", (1, 0))[0] >= .99:
            x, y = spans[0]["origin"]
            starts = [start for inset, start in insets
                      if inset.x0 <= x <= inset.x1 and inset.y0 <= y <= inset.y1]
            widths = [(span["bbox"][2] - span["bbox"][0]) / len(span["text"])
                      for span in spans if len(span["text"]) >= 2]
            if starts and widths and (pitch := median(widths)) > 0:
                shift = (x - max(starts)) / pitch
                indent = round(shift)
                if 0 < indent <= 80 and abs(shift - indent) <= .28:
                    reading = " " * indent + reading
        if reading:
            result.append(reading)
    return "\n".join(result)


# A scanned page's own invisible OCR text layer reports whatever the OCR
# engine's font model happened to name and flag - confirmed on a real
# fixture (RFC 0001 §2.4's decimal/binary table): every span reads
# "Times-Roman", flags=4 (serif only, no bold bit), even though the page's
# own pixels print visibly heavier strokes than that. flags-based is_bold
# (below) has nothing real to read on a page like that - not a bug in the
# flag check, the signal simply does not exist there. A scanned page is
# detected the same way a table on one was found to be scanned earlier in
# this project (get_images()/get_drawings()): one or more raster images and
# not a single vector line - a real digitally-typeset PDF always draws at
# least some vector content even when it also embeds photos.
#
# Kept even though it measures WORSE on the stop-listed visual-overlay
# test's own pixel-diff metric (both fixtures: see the commit that added
# this) - that metric squeezes every crop to a fixed mask size and counts
# raw ink disagreement, which does not distinguish "closer to the source's
# real print weight" from "wider glyphs shifted the layout". Kept per
# explicit user judgement, made by eye against the real source scan, that
# matching the source's own print weight reads as closer to the original
# than the metric's own number reflects.
_STROKE_INK_THRESHOLD = 160
_STROKE_BOLD_PT = 1.7  # calibrated against two real scanned fixtures - see below


def _is_scanned_page(page: Any) -> bool:
    try:
        images = page.get_images()
    except Exception:
        return False
    if not images:
        return False
    try:
        drawings = page.get_drawings()
    except Exception:
        drawings = []
    return len(drawings) == 0


def _measure_stroke_pt(page: Any, rect: "fitz.Rect", zoom: float = 8.0) -> Optional[float]:
    """Median glyph stroke width within rect, in points, from real pixels.

    A row-wide crop's horizontal scan crosses table border lines, which
    contribute short runs that swamp real glyph strokes once text is
    sparse - confirmed measuring row-wide crops gave a noisy, backwards
    signal (a visibly thin-printed fixture measured "thicker" than a
    visibly bold one). Restricting the measurement to one line's own tight
    bbox (no border geometry inside it) removes that contamination - the
    same fix, one level up, as this project's own conclusion that a
    row's real height has to be measured per rendered COLUMN, not across
    unrelated content sharing a row by coincidence.
    """
    try:
        import numpy as np

        if rect.is_empty or rect.width * rect.height * zoom * zoom > 4_000_000:
            return None
        pix = page.get_pixmap(clip=rect, matrix=fitz.Matrix(zoom, zoom), colorspace=fitz.csGRAY)
    except Exception:
        return None
    if pix.width <= 0 or pix.height <= 0:
        return None
    arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
    grey = arr[:, :, 0].astype(np.int32)
    ink = grey < _STROKE_INK_THRESHOLD
    if not ink.any():
        return None
    # Pad left/right columns with 0 so every horizontal run has a +1 start and
    # -1 end even when ink touches the crop edge; equivalent to row-by-row scan.
    padded = np.pad(ink.astype(np.int8), ((0, 0), (1, 1)), mode="constant")
    diff = np.diff(padded, axis=1)
    starts = np.flatnonzero(diff == 1)
    ends = np.flatnonzero(diff == -1)
    runs = ends - starts
    if runs.size == 0:
        return None
    return float(np.median(runs)) / zoom


def _measure_is_bold(page: Any, line_bbox: Any) -> Optional[bool]:
    """Real, pixel-measured fallback for a scanned page's untrustworthy flags.

    Threshold is an ABSOLUTE stroke width in points, not normalised by
    font size: normalising by size was tried first and measured backwards
    on real fixtures too - a table set at 5.48pt rounds its own thin
    strokes up to whole rendered pixels even at 8x zoom, so the ratio
    reads as artificially heavier than a 14pt table's genuinely bold
    print. 1.7pt sits between the two real fixtures this was calibrated
    against: ~1.9pt measured on RFC 0001 §2.4's visibly bold decimal/
    binary table, ~1.3-1.5pt on the voltage-regulator fixture's
    normal-weight print.
    """
    try:
        rect = fitz.Rect(line_bbox)
    except Exception:
        return None
    stroke_pt = _measure_stroke_pt(page, rect)
    if stroke_pt is None:
        return None
    return stroke_pt > _STROKE_BOLD_PT


def _detect_heading_threshold(all_sizes: List[float]) -> float:
    if not all_sizes:
        return 999.0
    from collections import Counter
    counts = Counter(round(s, 1) for s in all_sizes)
    body_size = counts.most_common(1)[0][0]
    return body_size * 1.25



def _split_disjoint_text_runs(blocks):
    """Separate neighbouring positioned runs when MuPDF places them in one block."""
    for block in blocks:
        if block.get("type") != 0:
            yield block
            continue
        fragments = []
        for line in block.get("lines", []):
            groups = []
            for span in sorted((span for span in line["spans"] if span.get("text", "").strip()),
                               key=lambda value: value["bbox"][0]):
                if not groups or span["bbox"][0] - groups[-1][-1]["bbox"][2] > 3 * span["size"]:
                    groups.append([])
                groups[-1].append(span)
            for group in groups:
                box = (min(span["bbox"][0] for span in group), min(span["bbox"][1] for span in group),
                       max(span["bbox"][2] for span in group), max(span["bbox"][3] for span in group))
                fragments.append({**line, "spans": line["spans"] if len(groups) == 1 else group, "bbox": box})
        if any(
            min(a[3], b[3]) > max(a[1], b[1]) and max(a[0], b[0]) - min(a[2], b[2]) > 24
            for i, left in enumerate(fragments) for right in fragments[i + 1:]
            for a, b in [(left["bbox"], right["bbox"])]
        ):
            for fragment in fragments:
                yield {**block, "lines": [fragment], "bbox": fragment["bbox"]}
        else:
            yield block


class PdfSourceAdapter(BaseSourceAdapter):

    def __init__(self, capabilities: Optional[AdapterCapabilities] = None) -> None:
        if capabilities is None:
            capabilities = AdapterCapabilities(
                adapter_name="PdfSourceAdapter",
                supported_extensions=["pdf"],
                supported_mimeTypes=["application/pdf"],
                provides_visual_layout=True,
                provides_reading_order=True,
            )
        super().__init__(capabilities)

    def parse(
        self,
        stream: BinaryIO,
        source_uri: str,
        options: Optional[Dict[str, Any]] = None,
    ) -> KnowledgeDocument:
        try:
            if stream is None:
                raise SourceAdapterParseError("Input stream is None")
            # Always read from the stream once so parsing and SHA-256 operate on
            # the exact same bytes (no stream.name trust or TOCTOU window).
            max_pdf_bytes = int(os.environ.get("KAE_MAX_PDF_BYTES", str(512 * 1024 * 1024)))
            raw_bytes = stream.read(max_pdf_bytes + 1)
            if not isinstance(raw_bytes, bytes):
                raise SourceAdapterParseError("Stream read did not return bytes")
            if len(raw_bytes) > max_pdf_bytes:
                raise SourceAdapterParseError("PDF input exceeds maximum allowed size")
            try:
                pdf_doc = fitz.open(stream=raw_bytes, filetype="pdf")
            except Exception as e:
                raise SourceAdapterParseError(f"PyMuPDF failed to open PDF: {e}") from e
            source_sha256 = hashlib.sha256(raw_bytes).hexdigest()
        except SourceAdapterParseError:
            raise
        except Exception as e:
            raise SourceAdapterParseError(f"Failed to read PDF stream: {e}") from e

        try:
            timestamp = datetime.now(timezone.utc).isoformat()
            provenance = ProvenanceInfo(
                adapter_name=self.capabilities.adapter_name,
                extraction_timestamp_utc=timestamp,
                source_sha256=source_sha256,
            )

            title = fallback_title(source_uri)
            pdf_title = pdf_doc.metadata.get("title", "").strip() if pdf_doc.metadata else ""
            if pdf_title:
                title = pdf_title

            doc = KnowledgeDocument(
                title=title,
                source_uri=source_uri,
                source_type="pdf",
                provenance_info=provenance,
                metadata={"page_count": len(pdf_doc)},
            )

            opts = options or {}
            # Whole document by default. A silent min(50, …) default truncated every
            # book longer than 50 pages — for a book pipeline that is data loss, not
            # a safety limit. A memory-constrained deploy sets KAE_MAX_PAGES; a
            # per-call options["max_pages"] still overrides both.
            _env_cap = os.environ.get("KAE_MAX_PAGES")
            default_max = int(_env_cap) if _env_cap else len(pdf_doc)
            raw_max_pages = opts.get("max_pages")
            if raw_max_pages is None:
                max_pages = default_max
            elif isinstance(raw_max_pages, bool) or not isinstance(raw_max_pages, int) or raw_max_pages < 0:
                raise SourceAdapterParseError("Invalid max_pages option")
            else:
                max_pages = raw_max_pages

            # RFC 0008 §5.2: the adapter performs no semantic analysis (no heading
            # detection). It emits a flat block list under a single root container;
            # HeadingAnalyzer builds the heading hierarchy downstream. Typography
            # (font size, bold) is preserved in each block's StyleDescriptor.
            current_container = ContainerUnit(
                id=derive_source_id("root-container", source_uri, None, None, title),
                title=title,
                level=1,
                semantic_type=DOCUMENT_CONTAINER,
                provenance_info=provenance,
            )
            doc.root_containers.append(current_container)
        except SourceAdapterParseError:
            pdf_doc.close()
            raise
        except Exception as e:
            pdf_doc.close()
            raise SourceAdapterParseError(f"Failed to initialize PDF document: {e}") from e

        try:
            for page_idx in range(min(max_pages, len(pdf_doc))):
                page = pdf_doc.load_page(page_idx)
                page_is_scanned = _is_scanned_page(page)
                pw = float(page.rect.width) or 1.0
                ph = float(page.rect.height) or 1.0
                # Every bbox is normalised to its page, so the page's own size is
                # what turns it and a font size in points back into a layout. A
                # scan is rarely A4; assuming A4 drew every such page too small.
                doc.metadata.setdefault("page_sizes_pt", []).append([round(pw, 2), round(ph, 2)])
                flags = fitz.TEXT_PRESERVE_WHITESPACE
                blocks = (text_blocks(page, flags) if opts.get("recover_pdf_glyphs")
                          else page.get_text("dict", flags=flags)["blocks"])

                page_has_text = False
                code_insets = None
                occurrences: Dict[str, int] = {}

                def source_id(kind: str, bounds: NormalizedRect, text: str) -> str:
                    base = derive_source_id(kind, source_uri, page_idx, bounds, text)
                    # Count by the canonical id, which rounds the coordinates.
                    # Double draws can differ by a fraction of that precision.
                    ordinal = occurrences.get(base, 0)
                    occurrences[base] = ordinal + 1
                    return derive_source_id(kind, source_uri, page_idx, bounds, text, ordinal) if ordinal else base

                if opts.get("separate_positioned_runs"):
                    blocks = _split_disjoint_text_runs(blocks)
                for block in blocks:
                    btype = block.get("type", 0)
                    bbox = block.get("bbox", (0, 0, pw, ph))

                    # _norm_rect sorts the corners; a rotated/negative PyMuPDF bbox
                    # with x0 > x1 would otherwise trip NormalizedRect.__post_init__
                    # and abort the whole parse (the inline version here did).
                    norm_rect = _norm_rect(bbox, pw, ph)
                    if norm_rect.x0 >= norm_rect.x1:
                        continue
                    if norm_rect.y0 >= norm_rect.y1:
                        continue

                    if btype == 1:
                        img_data = block.get("image")
                        img_ext = block.get("ext", "png")
                        mime = f"image/{img_ext}" if img_ext else "image/png"
                        image_uri = ""
                        if img_data:
                            img_sha = hashlib.sha256(img_data).hexdigest()
                            image_uri = f"artifact://{img_sha}"

                        fig = FigureBlock(
                            id=source_id("figure", norm_rect, image_uri),
                            image_uri=image_uri,
                            mime_type=mime,
                            alt_text="",
                            parent_container_id=current_container.id,
                            provenance_info=provenance,
                            visual_layout=VisualLayout(
                                bounding_box=norm_rect,
                                page_or_screen_index=page_idx,
                            ),
                        )
                        current_container.children.append(fig)
                        continue

                    if btype != 0:
                        continue

                    lines = block.get("lines", [])
                    if not lines:
                        continue

                    line_texts: List[str] = []
                    block_spans_info: List[Dict[str, Any]] = []
                    is_mono_block = True
                    max_font_size = 0.0
                    is_bold_block = False

                    line_records: List[Dict[str, Any]] = []
                    for line in lines:
                        line_parts: List[str] = []
                        for span in line.get("spans", []):
                            text = span.get("text", "")
                            if not text:
                                continue
                            if not text.strip():
                                # A space the PDF wrote as a span of its own (one
                                # text run per word, common in TeX output) is still
                                # part of the line. Dropping it glued "Command Line
                                # Editing" into "CommandLineEditing". It carries no
                                # style of its own, so it stays out of the stats.
                                line_parts.append(text)
                                continue
                            page_has_text = True
                            line_parts.append(text)
                            font_name = span.get("font", "")
                            font_size = span.get("size", 12.0)
                            flags = span.get("flags", 0)
                            is_bold = bool(flags & (1 << 4))
                            is_italic = bool(flags & (1 << 1))
                            is_mono = _is_monospace(font_name)
                            if not is_mono:
                                is_mono_block = False
                            if font_size > max_font_size:
                                max_font_size = font_size
                            if is_bold:
                                is_bold_block = True
                            block_spans_info.append({
                                "text": text,
                                "font": font_name,
                                "size": font_size,
                                "bold": is_bold,
                                "italic": is_italic,
                                "mono": is_mono,
                            })
                        joined_line = "".join(line_parts).strip()
                        if joined_line:
                            line_texts.append(joined_line)
                            first = line.get("spans", [{}])[0] if line.get("spans") else {}
                            line_bold = bool(first.get("flags", 0) & (1 << 4))
                            if not line_bold and page_is_scanned and line.get("bbox"):
                                measured = _measure_is_bold(page, line["bbox"])
                                if measured is not None:
                                    line_bold = measured
                            line_records.append({
                                "text": joined_line,
                                "bbox": line.get("bbox"),
                                "font": first.get("font", ""),
                                "size": first.get("size", 12.0),
                                "bold": line_bold,
                                "italic": bool(first.get("flags", 0) & (1 << 1)),
                                "mono": _is_monospace(first.get("font", "")),
                            })

                    full_text = " ".join(line_texts).strip()
                    if not full_text:
                        continue

                    style = StyleDescriptor(
                        font_family=block_spans_info[0]["font"] if block_spans_info else "sans-serif",
                        font_size_pt=max_font_size,
                        is_bold=is_bold_block,
                        is_monospace=is_mono_block,
                    )
                    layout = VisualLayout(
                        bounding_box=norm_rect,
                        page_or_screen_index=page_idx,
                        style=style,
                    )

                    if is_mono_block:
                        if code_insets is None:
                            code_insets = _code_insets(page)
                        code_text = _code_text(lines, code_insets)
                        ext_conf = _extraction_confidence(code_text)
                        code = CodeBlock(
                            id=source_id("code", norm_rect, code_text),
                            code_text=code_text,
                            parent_container_id=current_container.id,
                            provenance_info=provenance,
                            visual_layout=layout,
                            extraction_confidence=ext_conf,
                            classification_confidence=0.80,
                            confidence_score=min(ext_conf, 0.80),
                        )
                        current_container.children.append(code)
                    else:
                        # One inline per source line, each with the line's own bbox
                        # and style. Collapsing a block's lines into a single span
                        # discards the geometry the assembler needs to rebuild a
                        # laid-out page — a two-column contents list comes back as
                        # one run-on paragraph (RFC 0021 §3, §5.4).
                        inlines: List[InlineUnit] = []
                        for rec in line_records:
                            line_layout = VisualLayout(
                                bounding_box=_norm_rect(rec["bbox"], pw, ph),
                                page_or_screen_index=page_idx,
                                style=StyleDescriptor(
                                    font_family=rec["font"] or "sans-serif",
                                    font_size_pt=rec["size"],
                                    is_bold=rec["bold"],
                                    is_italic=rec["italic"],
                                    is_monospace=rec["mono"],
                                ),
                            )
                            inline = TextLineInline(spans=[StyledTextSpan(
                                text=rec["text"], visual_layout=line_layout,
                            )])
                            inline.visual_layout = line_layout
                            inlines.append(inline)
                        if not inlines:
                            inlines = [TextLineInline(spans=[StyledTextSpan(
                                text=full_text,
                                visual_layout=VisualLayout(
                                    bounding_box=norm_rect,
                                    page_or_screen_index=page_idx,
                                    style=style,
                                ),
                            )])]
                        ext_conf = _extraction_confidence(full_text)
                        # UnknownBlock, not ParagraphBlock: the adapter cannot judge
                        # whether this run of text is prose, a heading, a caption, or
                        # a table row without semantic analysis (RFC 0008 §5.2) — that
                        # judgment belongs to the classification analyzers downstream.
                        para = UnknownBlock(
                            id=source_id("paragraph", norm_rect, full_text),
                            inlines=inlines,
                            parent_container_id=current_container.id,
                            provenance_info=provenance,
                            visual_layout=layout,
                            extraction_confidence=ext_conf,
                            classification_confidence=INITIAL_CLASSIFICATION_CONFIDENCE,
                            confidence_score=min(ext_conf, INITIAL_CLASSIFICATION_CONFIDENCE),
                        )
                        if opts.get("recover_pdf_glyphs") and len(lines) == 1 and (math := native_math_line(lines[0])):
                            para.metadata["pdf_formula_latex"], para.metadata["pdf_formula_reading"] = math
                        current_container.children.append(para)

                if not page_has_text:
                    placeholder = UnknownBlock(
                        id=derive_source_id(
                            "ocr-placeholder", source_uri, page_idx, None, ""
                        ),
                        inlines=[TextLineInline(spans=[StyledTextSpan(text="")])],
                        parent_container_id=current_container.id,
                        provenance_info=provenance,
                        visual_layout=VisualLayout(
                            bounding_box=NormalizedRect(0.0, 0.0, 1.0, 1.0),
                            page_or_screen_index=page_idx,
                        ),
                        # Nothing was extracted, so nothing is certain. A page we
                        # could not read must not be reported as confidently empty:
                        # downstream that reads as fact, and the UI showed 100% on
                        # eight unreadable scan pages.
                        extraction_confidence=0.1,
                        classification_confidence=0.1,
                        confidence_score=0.1,
                    )
                    current_container.children.append(placeholder)
                    try:
                        has_images = bool(page.get_images())
                    except Exception:
                        has_images = False
                    if has_images:
                        if not placeholder.metadata:
                            placeholder.metadata = {}
                        placeholder.metadata["needs_ocr"] = True
        except SourceAdapterParseError:
            raise
        except Exception as e:
            raise SourceAdapterParseError(f"Failed to parse PDF pages: {e}") from e
        finally:
            pdf_doc.close()

        if not doc.root_containers[0].children:
            doc.root_containers[0].metadata["empty"] = True

        return doc
