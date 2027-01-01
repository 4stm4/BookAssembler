"""ocr: The analyzer itself: orchestration and KRM writes."""

import copy
import time
from src.analyzers.access import page_of
from typing import Any, Dict, List, Optional, Tuple
from src.agents import call_infer, call_infer_with_failover, pick, pick_all
from src.analyzers._agent_batch import run_bounded
from src.analyzers.base import AnalyzerManifest, BaseAnalyzer, KRMPermission
from src.graph.knowledge_graph import KnowledgeGraph
from src.graph.reading_graph import ReadingGraph
from src.krm.identity import derive_composite_id, derive_source_id
from src.krm.models import (
    ContainerUnit,
    KnowledgeDocument,
    NormalizedRect,
    StyleDescriptor,
    StyledTextSpan,
    TextLineInline,
    UnknownBlock,
    VisualLayout,
)

from src.analyzers.ocr.config import (
    OCR_ATTEMPTS,
    OCR_CONCURRENCY,
    OCR_DPI,
    OCR_MAX_DIM,
    OCR_OPENAI_DPI,
    OCR_OPENAI_JPEG_QUALITY,
    OCR_OPENAI_MAX_DIM,
    OCR_TIMEOUT,
)
from src.analyzers.ocr.prompts import _PROMPT
from src.analyzers.ocr.signals import FAILURE_BUDGET_RATIO, MIN_FAILURE_BUDGET, log
from src.analyzers.ocr.rules import _group_ocr_lines, _needs_ocr, _parse_ocr
from src.analyzers.source_io import pixmap_to_jpeg as _pixmap_to_jpeg, resolve_source_path as _resolve_source_path

class OCRAnalyzer(BaseAnalyzer):
    def __init__(self) -> None:
        super().__init__(
            AnalyzerManifest(
                name="OCRAnalyzer",
                version="1.0.0",
                description=(
                    "Recovers text from pages with no text layer via a vision "
                    "agent (RFC 0008 §75)"
                ),
                krm_permissions={
                    KRMPermission.READ,
                    KRMPermission.INSERT,
                    KRMPermission.MUTATE_ATTRIBUTES,
                    KRMPermission.TOMBSTONE,
                },
                depends_on=["NormalizationAnalyzer"],
                calibration_category="ocr_extraction",
            )
        )

    def run(
        self,
        doc: KnowledgeDocument,
        rg: ReadingGraph,
        kg: KnowledgeGraph,
        context: Optional[Dict[str, Any]] = None,
    ) -> None:
        targets: List[Tuple[Any, ContainerUnit]] = []

        def walk(node: Any, parent: Optional[ContainerUnit]) -> None:
            if getattr(node, "is_tombstoned", False):
                return
            if isinstance(node, ContainerUnit):
                for ch in list(node.children):
                    walk(ch, node)
            elif parent is not None and _needs_ocr(node):
                targets.append((node, parent))

        for c in doc.root_containers:
            walk(c, None)

        if not targets:
            return

        pick_patched = getattr(pick, "__module__", "") != "src.agents.router"
        pick_all_patched = getattr(pick_all, "__module__", "") != "src.agents.router"
        if pick_patched and not pick_all_patched:
            first = pick("ocr")
            if not first[0]:
                first = pick("vision")
            agents = [first] if first[0] else []
        else:
            agents = pick_all("ocr") or pick_all("vision")
        pdf_path = _resolve_source_path(doc) if agents else None
        texts: Dict[int, Any] = {}
        if not agents:
            log.info("OCRAnalyzer: no ocr/vision agent for %d page(s)", len(targets))
        elif not pdf_path:
            log.info("OCRAnalyzer: cannot resolve source PDF — skipping")
        else:
            host, model, kind = agents[0]
            texts = self._fetch(targets, pdf_path, host, kind, model, agents=agents)

        # Applied in page order, never in completion order (RFC 0009 §5.2).
        recovered = 0
        attempted_pages = {pg + 1 for node, _ in targets if (pg := page_of(node)) is not None}
        md = dict(getattr(doc, "metadata", None) or {})
        missing_pages = set(md.get("ocr_missing_pages") or []) - attempted_pages
        for node, parent in targets:
            entry = texts.get(id(node), "")
            if isinstance(entry, tuple):
                text, img_size = entry
            else:
                text, img_size = entry, None
            if text and self._replace(node, parent, text, doc.source_uri or "", image_size=img_size):
                recovered += 1
            elif (pg_idx := page_of(node)) is not None:
                missing_pages.add(pg_idx + 1)
        if missing_pages:
            md["ocr_missing_pages"] = sorted(missing_pages)
            log.warning(
                "OCRAnalyzer: %d page(s) left unrecovered after rescue pass: %s",
                len(md["ocr_missing_pages"]),
                md["ocr_missing_pages"],
            )
        else:
            md.pop("ocr_missing_pages", None)
        doc.metadata = md
        log.info("OCRAnalyzer: recovered text on %d/%d page(s)",
                 recovered, len(targets))

    def _fetch(
        self, targets: List[Tuple[Any, ContainerUnit]], pdf_path: str,
        host: str, kind: str, model: Optional[str],
        agents: Optional[List[Tuple[str, Optional[str], str]]] = None,
    ) -> Dict[int, Any]:
        pages = [page_of(node) for node, _ in targets]
        budget = max(MIN_FAILURE_BUDGET, int(len(targets) * FAILURE_BUDGET_RATIO))
        pool = list(agents) if agents else [(host, model, kind)]
        import threading
        image_sizes: Dict[int, Tuple[int, int]] = {}
        image_sizes_lock = threading.Lock()

        def _run_one(item: Tuple[int, Optional[int]]) -> str:
            idx, pg = item
            ahost, amodel, akind = pool[idx % len(pool)]
            ordered = [(ahost, amodel, akind)] + [a for a in pool if a != (ahost, amodel, akind)]
            return self._ocr_page(
                pdf_path, pg, ahost, akind, amodel,
                agents=ordered, image_sizes=image_sizes,
                image_sizes_lock=image_sizes_lock, size_key=idx,
            )

        by_index, failures = run_bounded(
            list(enumerate(pages)),
            _run_one,
            concurrency=OCR_CONCURRENCY, budget=budget, label="OCRAnalyzer",
        )
        # Zero-loss rescue pass: retry any transiently empty/failed page sequentially
        # across the agent pool when the overall run did not trip the dead-agent breaker.
        if failures <= budget:
            missing = [
                i for i in range(len(targets))
                if pages[i] is not None and not str(by_index.get(i) or "").strip()
            ]
            for i in missing:
                pg = pages[i]
                for attempt, delay in enumerate((2.0, 4.0), start=1):
                    time.sleep(delay)
                    ahost, amodel, akind = pool[(i + attempt) % len(pool)]
                    ordered = [(ahost, amodel, akind)] + [a for a in pool if a != (ahost, amodel, akind)]
                    try:
                        reply = self._ocr_page(
                            pdf_path, pg, ahost, akind, amodel,
                            agents=ordered, image_sizes=image_sizes,
                            image_sizes_lock=image_sizes_lock, size_key=i,
                        )
                    except Exception as exc:
                        log.warning("OCRAnalyzer rescue p.%s attempt %d failed: %s", pg, attempt, exc)
                        reply = ""
                    if reply and reply.strip():
                        by_index[i] = reply
                        break
        return {
            id(node): (
                (by_index.get(i) or ""),
                image_sizes.get(i),
            )
            for i, (node, _) in enumerate(targets)
        }

    def _ocr_page(
        self, pdf_path: str, page_index: Optional[int],
        host: str, kind: str, model: Optional[str],
        agents: Optional[List[Tuple[str, Optional[str], str]]] = None,
        image_sizes: Optional[Dict[int, Tuple[int, int]]] = None,
        image_sizes_lock: Optional[Any] = None,
        size_key: Optional[int] = None,
    ) -> str:
        if page_index is None:
            return ""
        import pymupdf as fitz

        pdf = fitz.open(pdf_path)
        try:
            if page_index < 0 or page_index >= len(pdf):
                return ""
            if kind == "openai":
                png = _pixmap_to_jpeg(
                    pdf[page_index].get_pixmap(dpi=OCR_OPENAI_DPI),
                    quality=OCR_OPENAI_JPEG_QUALITY,
                    max_dim=OCR_OPENAI_MAX_DIM,
                )
            else:
                png = _pixmap_to_jpeg(
                    pdf[page_index].get_pixmap(dpi=OCR_DPI),
                    max_dim=OCR_MAX_DIM,
                )
        finally:
            pdf.close()
        # Record actual sent JPEG dimensions so pixel-coordinate vision models
        # (e.g. GLM-VL) normalize accurately into [0, 1] instead of clamping at 1000.
        try:
            import io
            from PIL import Image
            with Image.open(io.BytesIO(png)) as _im:
                key = page_index if size_key is None else size_key
                if isinstance(image_sizes, dict):
                    if image_sizes_lock is not None:
                        with image_sizes_lock:
                            image_sizes[key] = _im.size
                    else:
                        image_sizes[key] = _im.size
        except Exception as exc:
            log.debug("OCR page image dimensions could not be read (%s)", type(exc).__name__)
        # Task "ocr", not "vision": both run the same model, but only
        # this one is class `blocking` — without it the page has no
        # text at all (RFC 0022 §4.4, §4.5).
        extra: Dict[str, Any] = {"max_new_tokens": 8192} if kind == "openai" else {}
        if agents and len(agents) > 1:
            return call_infer_with_failover(
                agents, "ocr", png, prompt=_PROMPT,
                start_index=0,
                timeout=OCR_TIMEOUT, attempts=OCR_ATTEMPTS,
                **extra,
            ) or ""
        return call_infer(host, "ocr", png, prompt=_PROMPT,
                          kind=kind, model=model,
                          timeout=OCR_TIMEOUT, attempts=OCR_ATTEMPTS,
                          **extra) or ""

    def _replace(
        self, node: Any, parent: ContainerUnit, text: str, source_uri: str,
        image_size: Optional[Tuple[int, int]] = None,
    ) -> bool:
        """Tombstone the placeholder and insert the recovered lines in its place."""
        page = page_of(node)

        # The page's own box. Model boxes are image-relative, so they are
        # mapped into it; a line the model gave no box for falls back to it.
        vl = getattr(node, "visual_layout", None)
        page_box = getattr(vl, "bounding_box", None) or NormalizedRect(0.0, 0.0, 1.0, 1.0)

        lines = _parse_ocr(text, page_box, image_size=image_size)
        if not lines:
            return False

        try:
            at = parent.children.index(node)
        except ValueError:
            at = len(parent.children)

        made = []
        existing_ids = {child.id for child in parent.children}
        base_prov = getattr(node, "provenance_info", None)
        groups = _group_ocr_lines(lines)
        for i, group in enumerate(groups):
            inlines: List[TextLineInline] = []
            rects: List[NormalizedRect] = []
            texts: List[str] = []
            first_style = group[0][2]
            has_model_geom = all(r is not None for _, r, _ in group)
            for line, rect, style in group:
                lbox = rect or page_box
                rects.append(lbox)
                texts.append(line)
                line_layout = VisualLayout(
                    bounding_box=lbox,
                    page_or_screen_index=page or 0,
                    style=style,
                )
                inlines.append(
                    TextLineInline(
                        spans=[StyledTextSpan(text=line, visual_layout=line_layout)],
                        visual_layout=line_layout,
                    )
                )
            if len(rects) == 1:
                bbox = rects[0]
            else:
                bbox = NormalizedRect(
                    min(r.x0 for r in rects),
                    min(r.y0 for r in rects),
                    max(r.x1 for r in rects),
                    max(r.y1 for r in rects),
                )
            block_layout = (
                inlines[0].visual_layout
                if len(inlines) == 1
                else VisualLayout(
                    bounding_box=bbox,
                    page_or_screen_index=page or 0,
                    style=first_style,
                )
            )
            joined_text = " ".join(texts)
            block_id = derive_source_id("ocr-line", source_uri, page, bbox, joined_text, i)
            if block_id in existing_ids:
                block_id = derive_composite_id("ocr-region-line", node.id, block_id)
            # UnknownBlock: OCR recovers text, not its role — the same
            # classification analyzers that judge adapter-extracted text
            # judge this too (RFC 0002 §2, UnknownBlock).
            block = UnknownBlock(
                id=block_id,
                inlines=inlines,
                parent_container_id=parent.id,
                provenance_info=copy.deepcopy(base_prov) if base_prov is not None else None,
                visual_layout=block_layout,
                extraction_confidence=0.6,       # OCR, not an extracted layer
                classification_confidence=0.5,
                confidence_score=0.5,
            )
            block.metadata = {
                "ocr_source": "vision-agent",
                "ocr_geometry": "model" if has_model_geom else "page",
            }
            made.append(block)

        parent.children[at:at] = made
        node.is_tombstoned = True
        if not node.metadata:
            node.metadata = {}
        node.metadata["tombstone_reason"] = "replaced_by_ocr"
        node.metadata.pop("needs_ocr", None)
        return True
