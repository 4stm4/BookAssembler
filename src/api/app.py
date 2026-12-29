"""
FastAPI REST API Layer for Knowledge Assembly Engine (KAE).

Implements REST API endpoints according to KAE specifications:
- POST /api/v1/documents/upload
- GET /api/v1/jobs/{job_id}/status
- GET /api/v1/hitl/pending
- POST /api/v1/hitl/correct
- GET /api/v1/graph/{job_id}
- GET /api/v1/sep/providers
- POST /api/v1/sep/providers
- GET /api/v1/sep/providers/{provider_id}/browse
- POST /api/v1/sep/providers/{provider_id}/import

Guarantees:
- Strict typing (100% mypy --strict compatible)
- Integrates JobManager, HITLManager, KnowledgeDocument, and SEPManager
"""

import asyncio
from contextlib import AsyncExitStack, asynccontextmanager
import io
import json
import logging
import os
from tempfile import NamedTemporaryFile
import threading
import time
from typing import Any, AsyncGenerator, BinaryIO, Dict, List, Literal, Optional, Union
from uuid import UUID, uuid4

logging.basicConfig(level=logging.INFO, format="%(levelname)s:%(name)s:%(message)s")

from fastapi import (
    FastAPI,
    File,
    HTTPException,
    Query,
    Request,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
    status,
)
from fastapi.responses import FileResponse, Response, StreamingResponse
from pydantic import BaseModel, Field, ValidationError, field_validator

from src.adapters import create_default_registry
from src.api.auth import APIAuthMiddleware
from src.api.stores import BoundedLRU, DocStore
from src.jobs.resource_guard import ResourceGuard
from src.ai_layer.chunker import SemanticChunker
from src.ai_layer.exporter import AIKnowledgeExporter
from src.api.sft import sft_router
from src.api.corpora import corpus_router
from src.eval.retrieval import DatasetGenerator, RetrievalEvaluator
from src.analyzers import PipelineRunner, create_configured_pipeline
from src.analyzers.ocr.rules import recover_truncated_ocr_text
from src.audit.logger import AuditLogger
from src.graph.knowledge_graph import KnowledgeGraph
from src.graph.reading_graph import ReadingGraph
from src.adapters.providers import (
    BaseSEPProvider,
    RemoteFileItem,
    SEPConfig,
    SEPManager,
    SEPType,
)
from src.hitl.manager import CorrectionStatus, HITLManager, HITLTaskItem
from src.jobs.manager import JobManager, JobRecord, JobStatus
from src.jobs.pyjobkit_bridge import PyJobKitBridge
from src.krm.models import (
    AlgorithmBlock,
    BaseKRMNode,
    BibEntryBlock,
    CalloutBlock,
    CaptionBlock,
    CodeBlock,
    ContainerUnit,
    DiagramBlock,
    EphemeraBlock,
    FigureBlock,
    FootnoteBlock,
    FormulaBlock,
    IndexEntryBlock,
    KnowledgeDocument,
    ListBlock,
    ListItemBlock,
    MathInline,
    NormalizedRect,
    ParagraphBlock,
    ProvenanceInfo,
    SidebarBlock,
    TocEntryBlock,
    StyledTextSpan,
    TableBlock,
    TableCell,
    TextLineInline,
    BlankPageBlock,
    TitlePageBlock,
    UnknownBlock,
)


# --- Pydantic Schemas ---

class DocumentUploadRequest(BaseModel):
    source_uri: Optional[str] = None
    content: Optional[str] = None

    @field_validator("source_uri")
    @classmethod
    def _names_no_file_here(cls, uri: Optional[str]) -> Optional[str]:
        # A text payload carries its content; its name is a label. One that
        # names a file on this server - file://, upload://, sep://, a path -
        # had the analyzers read that file as the document's source
        # (source_io.resolve_source_path): any PDF on the host, or another
        # job's.
        if uri is None:
            return uri
        name = uri.strip()
        if (name.lower().startswith(("file:", "upload:", "sep:"))
                or name.startswith(("/", "\\")) or os.path.isabs(name)):
            raise ValueError(
                "source_uri of a text payload must not name a file on the server")
        return uri


class DocumentUploadResponse(BaseModel):
    job_id: str
    status: str
    source_uri: str


async def _json_payload(request: Request) -> Optional[DocumentUploadRequest]:
    """The text payload a JSON request carries to the upload endpoint; None
    where the request is no JSON.

    The endpoint takes a file too, so FastAPI reads its body as a form: a
    JSON body - what the web client sends for a text document
    (src/api/client.ts) - left `payload` unset, and the upload came out an
    empty document named "upload://file.txt"."""
    if "application/json" not in request.headers.get("content-type", ""):
        return None
    try:
        return DocumentUploadRequest.model_validate(await request.json())
    except (ValueError, ValidationError) as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Not a document upload payload: {exc}",
        )


class JobStatusResponse(BaseModel):
    job_id: str
    status: str
    source_uri: str
    created_at: str
    updated_at: str
    error_message: Optional[str] = None


class HITLTaskResponse(BaseModel):
    task_id: str
    target_krm_id: str
    current_confidence: float
    status: str
    suggested_fix: Dict[str, Any]
    reviewer_id: Optional[str] = None


class HumanCorrectionRequest(BaseModel):
    task_id: str
    reviewer_id: str
    correction_payload: Dict[str, Any] = Field(default_factory=dict)


class HumanCorrectionResponse(BaseModel):
    status: str
    task_id: str
    reviewer_id: str


class GraphVisualizationResponse(BaseModel):
    job_id: str
    knowledge_graph: Dict[str, Any]
    reading_graph: Dict[str, Any]


# --- SEP Pydantic Schemas ---

class SEPProviderCreateRequest(BaseModel):
    name: str
    sep_type: str
    credentials: Dict[str, str] = Field(default_factory=dict)
    options: Dict[str, Any] = Field(default_factory=dict)


class SEPProviderResponse(BaseModel):
    provider_id: str
    name: str
    sep_type: str
    is_active: bool


class RemoteFileItemResponse(BaseModel):
    file_id: str
    name: str
    is_directory: bool
    size_bytes: int
    mime_type: str
    path: str
    modified_at_utc: str


class SEPImportRequest(BaseModel):
    file_id: str


class SEPImportResponse(BaseModel):
    job_id: str
    status: str
    source_uri: str


def _krm_json_scalar(value: object) -> bool | int | float | str:
    """Represent NumPy measurements in saved KRM as native JSON scalars."""
    import numpy as np

    if isinstance(value, np.generic):
        scalar = value.item()
        if type(scalar) in (bool, int, float, str):
            return scalar
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


# --- Global Application State & Factory ---

def create_app() -> FastAPI:
    """
    Application factory for Knowledge Assembly Engine REST API.
    """
    # The service's start and stop (FastAPI's lifespan; on_event is
    # deprecated): the persisted documents restored and the job worker
    # started, the worker stopped. What it calls is this factory's own,
    # defined below - there by the time the app starts.
    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncGenerator[None, None]:
        _load_persisted_docs()
        await pyjobkit_bridge.init()
        await _restore_pending_jobs()
        await recover_corpora()
        pyjobkit_bridge.start_worker()
        try:
            async with AsyncExitStack() as stack:
                if learning_mcp is not None:
                    await stack.enter_async_context(learning_mcp.session_manager.run())
                yield
        finally:
            await pyjobkit_bridge.stop_worker()

    app = FastAPI(
        title="Knowledge Assembly Engine API",
        version="1.0.0",
        description="REST API for document ingestion, jobs tracking, HITL verification, graph visualizer, and SEP endpoints",
        lifespan=lifespan,
    )

    if auth_password := os.environ.get("KAE_AUTH_PASSWORD"):
        app.add_middleware(APIAuthMiddleware, user=os.environ.get("KAE_AUTH_USER") or "admin", password=auth_password)

    job_manager = JobManager()
    hitl_manager = HITLManager()
    sep_manager = SEPManager()
    _pjk_backend = os.environ.get("KAE_PYJOBKIT_BACKEND", "sqlite").strip().lower()
    _pjk_db = (
        None
        if _pjk_backend == "memory"
        else os.path.join(os.environ.get("KAE_DATA_DIR", ".kae"), "pyjobkit.db")
    )
    pyjobkit_bridge = PyJobKitBridge(db_path=_pjk_db)
    adapter_registry = create_default_registry()
    audit_logger = AuditLogger(log_dir=os.environ.get("KAE_DATA_DIR", ".kae"))

    app.state.pyjobkit_bridge = pyjobkit_bridge
    translation_task_ids: Dict[str, str] = {}

    # Auto-register NVMe SEP provider from environment
    kae_ssd_path = os.environ.get("KAE_SSD_PATH", "/data/kae")
    if os.path.isdir(kae_ssd_path):
        nvme_config = SEPConfig(
            name="RPi5 NVMe SSD (HAT+)",
            sep_type=SEPType.LOCAL_FS,
            # Stable id so sep:// source URIs survive restarts (was random uuid4).
            provider_id="nvme-local",
            options={"root_path": kae_ssd_path},
        )
        sep_manager.register_provider(nvme_config)

    def _job_dir(job_id: str) -> str:
        """The job's own directory on the SSD, or 404.

        A job id is one path component. Starlette decodes the path before it
        matches the route, so DELETE /api/v1/jobs/%2E%2E arrives as job_id
        "..", and the job's directory joined from it was the data root's
        parent - removed whole, with every job and whatever lay beside it.
        """
        if (job_id in ("", ".", "..") or "\x00" in job_id
                or "/" in job_id or "\\" in job_id):
            raise HTTPException(status_code=404, detail=f"No job '{job_id}'")
        return os.path.join(kae_ssd_path, job_id)

    def _count_nodes(doc: KnowledgeDocument) -> int:
        count = 0
        def walk(children: list) -> None:  # type: ignore[type-arg]
            nonlocal count
            for child in children:
                if getattr(child, "is_tombstoned", False):
                    continue
                count += 1
                if isinstance(child, ContainerUnit):
                    walk(child.children)
        for c in doc.root_containers:
            if getattr(c, "is_tombstoned", False):
                continue
            count += 1
            walk(c.children)
        return count

    def _serialize_lines(node: Any) -> List[Dict[str, Any]]:
        """Inlines that carry their own bbox, as flat {text, bbox, style}.

        Set when a merged block kept the geometry of the source lines it
        absorbed (RFC 0021 §5.4); empty for ordinary single-line blocks.
        """
        out: List[Dict[str, Any]] = []
        for inline in (getattr(node, "inlines", None) or []):
            vl = getattr(inline, "visual_layout", None)
            bb = getattr(vl, "bounding_box", None) if vl else None
            if not bb:
                continue
            text = " ".join(
                s.text for s in getattr(inline, "spans", []) if hasattr(s, "text")
            ).strip()
            if not text:
                continue
            entry: Dict[str, Any] = {
                "text": text,
                "bbox": [bb.x0, bb.y0, bb.x1, bb.y1],
            }
            st = getattr(vl, "style", None)
            if st:
                entry["style"] = {
                    "font_family": st.font_family,
                    "font_size_pt": st.font_size_pt,
                    "is_bold": st.is_bold,
                    "is_italic": st.is_italic,
                    "is_monospace": st.is_monospace,
                    "text_color_rgb": list(st.text_color_rgb),
                }
            out.append(entry)
        return out if len(out) > 1 else []

    def _serialize_document(doc: KnowledgeDocument, *, for_storage: bool = False) -> Dict[str, Any]:
        def _first_page(node: Any) -> Optional[int]:
            """Smallest page index found anywhere in this node's subtree."""
            vl = getattr(node, "visual_layout", None)
            if vl is not None:
                pi = getattr(vl, "page_or_screen_index", None)
                if isinstance(pi, int):
                    return pi
            best: Optional[int] = None
            for child in getattr(node, "children", []) or []:
                if getattr(child, "is_tombstoned", False):
                    continue
                cp = _first_page(child)
                if cp is not None and (best is None or cp < best):
                    best = cp
            return best

        def _last_page(node: Any) -> Optional[int]:
            """Largest page index anywhere in this node's subtree."""
            vl = getattr(node, "visual_layout", None)
            best: Optional[int] = None
            if vl is not None:
                pi = getattr(vl, "page_or_screen_index", None)
                if isinstance(pi, int):
                    best = pi
            for child in getattr(node, "children", []) or []:
                if getattr(child, "is_tombstoned", False):
                    continue
                cp = _last_page(child)
                if cp is not None and (best is None or cp > best):
                    best = cp
            return best

        def _layout_into(result: Dict[str, Any], node: Any) -> None:
            """Persist real bounding box + typography so page layout survives round-trip."""
            vl = getattr(node, "visual_layout", None)
            if vl is None:
                return
            pi = getattr(vl, "page_or_screen_index", None)
            if isinstance(pi, int):
                result["page_index"] = pi
            bb = getattr(vl, "bounding_box", None)
            if bb is not None:
                result["bbox"] = [bb.x0, bb.y0, bb.x1, bb.y1]
            st = getattr(vl, "style", None)
            if st is not None:
                result["style"] = {
                    "font_family": st.font_family,
                    "font_size_pt": st.font_size_pt,
                    "is_bold": st.is_bold,
                    "is_italic": st.is_italic,
                    "is_monospace": st.is_monospace,
                    "text_color_rgb": list(st.text_color_rgb),
                }

        def serialize_node(node: Any) -> Dict[str, Any]:
            result = _serialize_body(node)
            # Store real geometry (RFC 0002). The editor can also use inferred pages.
            _layout_into(result, node)
            # Per-line geometry, for any block whose inlines kept it. A block is
            # one PDF text block, which can span several laid-out lines; without
            # them the editor can only draw one box for a whole contents list
            # (RFC 0021 §3, §5.4).
            if "lines" not in result:
                lines = _serialize_lines(node)
                if lines:
                    result["lines"] = lines
            if for_storage and isinstance(node, (ParagraphBlock, UnknownBlock)):
                result["_inlines"] = [_serialize_inline(inline) for inline in node.inlines]
            if not for_storage and "page_index" not in result:
                cp = _first_page(node)
                if cp is not None:
                    result["page_index"] = cp
            # Containers span a page range — expose the last page so the UI can
            # show "стр.N–M" instead of just the first page.
            if isinstance(node, ContainerUnit):
                lp = _last_page(node)
                if lp is not None and lp != result.get("page_index"):
                    result["page_end"] = lp
            # Expose useful metadata to the UI: translations, agent-suggested type,
            # toc-entry parts, etc. (skip internal-only keys).
            md = getattr(node, "metadata", None) or {}
            if md:
                slim = {k: v for k, v in md.items() if k not in ("tombstone_reason",)}
                if slim:
                    result["metadata"] = slim
            return result

        def _serialize_inline(inline: Any) -> Dict[str, Any]:
            # Joining span strings loses boundaries and dropping line breaks
            # loses dehyphenation. Both change the source hash on reload.
            if isinstance(inline, MathInline):
                result = {"latex_code": inline.latex_code}
            else:
                spans = []
                for span in inline.spans:
                    item = {"text": span.text}
                    _layout_into(item, span)
                    spans.append(item)
                result = {"spans": spans}
            _layout_into(result, inline)
            return result

        def _serialize_body(node: Any) -> Dict[str, Any]:
            if isinstance(node, ContainerUnit):
                result = {
                    "id": node.id,
                    "type": "ContainerUnit",
                    "title": node.title,
                    "level": node.level,
                    "confidence_score": node.confidence_score,
                    "extraction_confidence": node.extraction_confidence,
                    "classification_confidence": node.classification_confidence,
                    "children": [
                        serialize_node(c) for c in node.children
                        if not getattr(c, "is_tombstoned", False)
                    ],
                }
                if node.semantic_type:
                    result["semantic_type"] = node.semantic_type
                return result
            elif isinstance(node, BlankPageBlock):
                result = {
                    "id": node.id,
                    "type": "BlankPageBlock",
                    "text": "",
                    "confidence_score": 1.0,
                }
                vl = getattr(node, "visual_layout", None)
                if vl and hasattr(vl, "page_or_screen_index"):
                    result["page_index"] = vl.page_or_screen_index
                return result
            elif isinstance(node, TitlePageBlock):
                text_parts = []
                for inline in (node.inlines or []):
                    for span in getattr(inline, "spans", []):
                        if hasattr(span, "text"):
                            text_parts.append(span.text)
                result = {
                    "id": node.id,
                    "type": "TitlePageBlock",
                    "text": "\n".join(text_parts),
                    "book_title": node.book_title,
                    "authors": node.authors,
                    "publisher": node.publisher,
                    "page_role": node.page_role,
                    "confidence_score": node.confidence_score,
                    "extraction_confidence": node.extraction_confidence,
                    "classification_confidence": node.classification_confidence,
                }
                vl = getattr(node, "visual_layout", None)
                if vl and hasattr(vl, "page_or_screen_index"):
                    result["page_index"] = vl.page_or_screen_index
                if vl and getattr(vl, "bounding_box", None):
                    bb = vl.bounding_box
                    result["bbox"] = [bb.x0, bb.y0, bb.x1, bb.y1]
                # Per-line geometry of the merged sources (RFC 0021 §5.4) — what
                # lets the editor place a title page instead of drawing one box.
                lines = _serialize_lines(node)
                if lines:
                    result["lines"] = lines
                return result
            elif isinstance(node, (ParagraphBlock, UnknownBlock)):
                # An UnknownBlock is a paragraph no analyzer has claimed yet
                # (the adapter's output, before UnknownResolver). It fell to
                # the fallback below, which keeps only id and type: saved so,
                # its text was gone, and the editor drew "UnknownBlock NaN%".
                text_parts = []
                for inline in (node.inlines or []):
                    if hasattr(inline, "spans"):
                        for span in inline.spans:
                            if hasattr(span, "text"):
                                text_parts.append(span.text)
                result = {
                    "id": node.id,
                    "type": type(node).__name__,
                    "text": " ".join(text_parts),
                    "confidence_score": node.confidence_score,
                    "extraction_confidence": node.extraction_confidence,
                    "classification_confidence": node.classification_confidence,
                }
                vl = getattr(node, "visual_layout", None)
                if vl and hasattr(vl, "page_or_screen_index"):
                    result["page_index"] = vl.page_or_screen_index
                return result
            elif isinstance(node, CodeBlock):
                return {
                    "id": node.id,
                    "type": "CodeBlock",
                    "text": node.code_text or "",
                    "programming_language": node.programming_language,
                    "has_line_numbers": node.has_line_numbers,
                    "confidence_score": node.confidence_score,
                }
            elif isinstance(node, DiagramBlock):
                # Must precede FigureBlock (DiagramBlock subclasses it).
                return {
                    "id": node.id,
                    "type": "DiagramBlock",
                    "caption_text": node.caption_text,
                    "labels": node.labels,
                    "confidence_score": node.confidence_score,
                    "extraction_confidence": node.extraction_confidence,
                    "classification_confidence": node.classification_confidence,
                }
            elif isinstance(node, FigureBlock):
                return {
                    "id": node.id,
                    "type": "FigureBlock",
                    "image_uri": node.image_uri or "",
                    "confidence_score": node.confidence_score,
                }
            elif isinstance(node, FormulaBlock):
                return {
                    "id": node.id,
                    "type": "FormulaBlock",
                    "text": node.latex_expression or "",
                    "confidence_score": node.confidence_score,
                }
            elif isinstance(node, CaptionBlock):
                result = {
                    "id": node.id,
                    "type": "CaptionBlock",
                    "text": node.caption_text,
                    "target_type": node.target_type,
                    "label_number": node.label_number,
                    "target_block_id": node.target_block_id,
                    "confidence_score": node.confidence_score,
                    "extraction_confidence": node.extraction_confidence,
                    "classification_confidence": node.classification_confidence,
                }
                vl = getattr(node, "visual_layout", None)
                if vl and hasattr(vl, "page_or_screen_index"):
                    result["page_index"] = vl.page_or_screen_index
                return result
            elif isinstance(node, BibEntryBlock):
                result = {
                    "id": node.id,
                    "type": "BibEntryBlock",
                    "cite_key": node.cite_key,
                    "authors": node.authors,
                    "year": node.year,
                    "title": node.title,
                    "text": node.raw_text,
                    "confidence_score": node.confidence_score,
                }
                vl = getattr(node, "visual_layout", None)
                if vl and hasattr(vl, "page_or_screen_index"):
                    result["page_index"] = vl.page_or_screen_index
                return result
            elif isinstance(node, FootnoteBlock):
                result = {
                    "id": node.id,
                    "type": "FootnoteBlock",
                    "marker": node.marker,
                    "footnote_number": node.footnote_number,
                    "text": node.text,
                    "ref_block_ids": list(node.ref_block_ids),
                    "confidence_score": node.confidence_score,
                }
                vl = getattr(node, "visual_layout", None)
                if vl and hasattr(vl, "page_or_screen_index"):
                    result["page_index"] = vl.page_or_screen_index
                return result
            elif isinstance(node, CalloutBlock):
                result = {
                    "id": node.id,
                    "type": "CalloutBlock",
                    "kind": node.kind,
                    "severity": node.severity,
                    "label": node.label,
                    "content": [
                        serialize_node(b) for b in node.content
                        if not getattr(b, "is_tombstoned", False)
                    ],
                    "confidence_score": node.confidence_score,
                }
                vl = getattr(node, "visual_layout", None)
                if vl and hasattr(vl, "page_or_screen_index"):
                    result["page_index"] = vl.page_or_screen_index
                return result
            elif isinstance(node, TocEntryBlock):
                result = {
                    "id": node.id,
                    "type": "TocEntryBlock",
                    "text": node.entry_text,
                    "chapter_number": node.chapter_number,
                    "page_label": node.page_label,
                    "level": node.level,
                    "target_page": node.target_page,
                    "anchor_id": node.anchor_id,
                    "confidence_score": node.confidence_score,
                    "extraction_confidence": node.extraction_confidence,
                    "classification_confidence": node.classification_confidence,
                }
                vl = getattr(node, "visual_layout", None)
                if vl and hasattr(vl, "page_or_screen_index"):
                    result["page_index"] = vl.page_or_screen_index
                return result
            elif isinstance(node, ListBlock):
                result = {
                    "id": node.id,
                    "type": "ListBlock",
                    "list_style": node.list_style,
                    "items": [
                        {
                            "id": it.id,
                            "type": "ListItemBlock",
                            "marker": it.marker,
                            "content": [
                                serialize_node(b) for b in it.content
                                if not getattr(b, "is_tombstoned", False)
                            ],
                        }
                        for it in node.items
                        if not getattr(it, "is_tombstoned", False)
                    ],
                    "confidence_score": node.confidence_score,
                }
                vl = getattr(node, "visual_layout", None)
                if vl and hasattr(vl, "page_or_screen_index"):
                    result["page_index"] = vl.page_or_screen_index
                return result
            elif isinstance(node, TableBlock):
                rows = []
                for row in node.grid:
                    cells = []
                    for cell in row:
                        cell_text = ""
                        for content in cell.content:
                            if isinstance(content, ParagraphBlock):
                                for inline in (content.inlines or []):
                                    for span in getattr(inline, "spans", []):
                                        if hasattr(span, "text"):
                                            cell_text += span.text
                        cells.append(cell_text)
                    rows.append(cells)
                result = {
                    "id": node.id,
                    "type": "TableBlock",
                    "rows": rows,
                    "confidence_score": node.confidence_score,
                }
                if for_storage:
                    result["_grid"] = [[serialize_node(cell) for cell in row] for row in node.grid]
                    result["_table_shape"] = {
                        "row_count": node.row_count,
                        "column_count": node.column_count,
                        "caption_id": node.caption_id,
                        "span_map": list(node.span_map.items()),
                    }
                vl = getattr(node, "visual_layout", None)
                if vl:
                    if hasattr(vl, "page_or_screen_index"):
                        result["page_index"] = vl.page_or_screen_index
                    bb = getattr(vl, "bounding_box", None)
                    if bb:
                        result["bbox"] = [bb.x0, bb.y0, bb.x1, bb.y1]
                return result
            elif isinstance(node, TableCell):
                return {
                    "id": node.id,
                    "type": "TableCell",
                    "content": [
                        serialize_node(child) for child in node.content
                        if not getattr(child, "is_tombstoned", False)
                    ],
                    "row_span": node.row_span,
                    "col_span": node.col_span,
                    "border_top": node.border_top,
                    "border_right": node.border_right,
                    "border_bottom": node.border_bottom,
                    "border_left": node.border_left,
                    "confidence_score": node.confidence_score,
                }
            elif isinstance(node, EphemeraBlock):
                return {
                    "id": node.id,
                    "type": "EphemeraBlock",
                    "ephemera_type": node.ephemera_type,
                    "repeated_text": node.repeated_text,
                    # The UI reads "text"; without it a running head renders as
                    # an empty box on the reconstructed page.
                    "text": node.repeated_text,
                    "confidence_score": node.confidence_score,
                }
            elif isinstance(node, AlgorithmBlock):
                return {
                    "id": node.id,
                    "type": "AlgorithmBlock",
                    "algorithm_name": node.algorithm_name,
                    "algorithm_number": node.algorithm_number,
                    "pseudocode": node.pseudocode,
                    "confidence_score": node.confidence_score,
                }
            elif isinstance(node, SidebarBlock):
                children = [
                    serialize_node(c) for c in node.content
                    if not getattr(c, "is_tombstoned", False)
                ]
                return {
                    "id": node.id,
                    "type": "SidebarBlock",
                    "sidebar_type": node.sidebar_type,
                    "content": children,
                    "confidence_score": node.confidence_score,
                }
            elif isinstance(node, IndexEntryBlock):
                subs = [
                    {"term": s.term, "page_refs": s.page_refs}
                    for s in node.subentries
                ] if node.subentries else []
                return {
                    "id": node.id,
                    "type": "IndexEntryBlock",
                    "term": node.term,
                    "page_refs": node.page_refs,
                    "subentries": subs,
                    "confidence_score": node.confidence_score,
                }
            fallback = {"id": getattr(node, "id", ""), "type": type(node).__name__}
            cp = _first_page(node)
            if cp is not None:
                fallback["page_index"] = cp
            return fallback

        # Forward-fill page numbers: every element sits on a physical page, so any
        # node missing an explicit page_index inherits the last one seen in reading order.
        def _fill_pages(nodes: List[Dict[str, Any]], last: List[Optional[int]]) -> None:
            for n in nodes:
                if isinstance(n.get("page_index"), int):
                    last[0] = n["page_index"]
                elif last[0] is not None:
                    n["page_index"] = last[0]
                if n.get("children"):
                    _fill_pages(n["children"], last)

        serialized = [
            serialize_node(c) for c in doc.root_containers
            if not getattr(c, "is_tombstoned", False)
        ]
        if not for_storage:
            _fill_pages(serialized, [None])

        semantic = []
        for su in getattr(doc, "semantic_units", []) or []:
            entry: Dict[str, Any] = {
                "id": su.id,
                "kind": type(su).__name__,
                "target_block_id": getattr(su, "target_block_id", ""),
            }
            for attr in ("statement_type", "name", "number", "proved_statement_id",
                         "term", "definition_text", "severity", "message_text",
                         "architecture_or_platform", "mnemonic_or_function",
                         "operands_or_arguments", "affected_flags_or_state"):
                val = getattr(su, attr, None)
                if val is not None and val != "" and val != []:
                    entry[attr] = val
            semantic.append(entry)

        data = {
            "title": doc.title,
            "source_uri": doc.source_uri,
            "source_type": doc.source_type,
            "page_count": doc.metadata.get("page_count", 0) if doc.metadata else 0,
            "page_sizes_pt": (doc.metadata or {}).get("page_sizes_pt") or [],
            "containers": serialized,
            "semantic_units": semantic,
        }
        if for_storage:
            metadata = doc.metadata or {}
            data["_translation_metadata"] = {
                key: metadata[key] for key in (
                    "translation_glossary", "ocr_missing_pages", "reviewed_index_pages", "toc_folio_note",
                )
                if key in metadata
            }
        return data

    def _rebuild_document(data: Dict[str, Any]) -> KnowledgeDocument:
        def _layout_from(n: Dict[str, Any], pg: int) -> Any:
            """A VisualLayout from a serialized bbox/style pair on page `pg`."""
            from src.krm.models import VisualLayout, NormalizedRect, StyleDescriptor
            bb = n.get("bbox")
            if isinstance(bb, list) and len(bb) == 4:
                # Clamp to KRM invariant #3: coords in [0,1], x0<=x1, y0<=y1.
                x0, y0, x1, y1 = (max(0.0, min(1.0, float(v))) for v in bb)
                if x0 > x1:
                    x0, x1 = x1, x0
                if y0 > y1:
                    y0, y1 = y1, y0
                rect = NormalizedRect(x0, y0, x1, y1)
            else:
                rect = NormalizedRect(0.0, 0.0, 1.0, 1.0)
            style = None
            sd = n.get("style")
            if isinstance(sd, dict):
                style = StyleDescriptor(
                    font_family=sd.get("font_family", "sans-serif"),
                    font_size_pt=float(sd.get("font_size_pt", 12.0)),
                    is_bold=bool(sd.get("is_bold", False)),
                    is_italic=bool(sd.get("is_italic", False)),
                    is_monospace=bool(sd.get("is_monospace", False)),
                    text_color_rgb=tuple(sd.get("text_color_rgb", [0, 0, 0])),
                )
            return VisualLayout(bounding_box=rect, page_or_screen_index=pg, style=style)

        def _restore_lines(n: Dict[str, Any]) -> Optional[List[Any]]:
            """One inline per serialized line, each with its own box (RFC 0021
            §5.4). Rebuilding a paragraph from its joined text alone put every
            line of it in one box: after a restart the editor could no longer
            lay a scanned page's lines over the scan."""
            if "_inlines" in n:
                return [_restore_inline(line) for line in n["_inlines"]]
            lines = n.get("lines")
            pg = n.get("page_index")
            if not isinstance(lines, list) or not lines or pg is None:
                return None
            out = []
            for ln in lines:
                vl = _layout_from(ln, pg)
                inline = TextLineInline(spans=[StyledTextSpan(text=ln.get("text", ""), visual_layout=vl)])
                inline.visual_layout = vl
                out.append(inline)
            return out

        def _restore_inline(line: Dict[str, Any]) -> Any:
            if "latex_code" in line:
                inline = MathInline(latex_code=line["latex_code"])
            else:
                spans = []
                for item in line["spans"]:
                    span = StyledTextSpan(text=item["text"])
                    _restore_layout(span, item)
                    spans.append(span)
                inline = TextLineInline(spans=spans)
            _restore_layout(inline, line)
            return inline

        def _restore_layout(node: Any, n: Dict[str, Any]) -> None:
            pg = n.get("page_index")
            if pg is not None:
                node.visual_layout = _layout_from(n, pg)
            ec = n.get("extraction_confidence")
            if ec is not None:
                node.extraction_confidence = ec
            cc = n.get("classification_confidence")
            if cc is not None:
                node.classification_confidence = cc
            md = n.get("metadata")
            if md:
                node.metadata = md

        def rebuild_node(n: Dict[str, Any]) -> Any:
            t = n.get("type", "")
            if t == "ContainerUnit":
                c = ContainerUnit(
                    title=n.get("title", ""),
                    level=n.get("level", 1),
                    confidence_score=n.get("confidence_score", 1.0),
                )
                c.id = n.get("id", c.id)
                if n.get("semantic_type"):
                    c.semantic_type = n["semantic_type"]
                _restore_layout(c, n)
                for ch in n.get("children", []):
                    c.children.append(rebuild_node(ch))
                return c
            elif t in ("ParagraphBlock", "UnknownBlock"):
                inlines = _restore_lines(n)
                if inlines is None:
                    inlines = [TextLineInline(spans=[StyledTextSpan(text=n.get("text", ""))])]
                p = (ParagraphBlock if t == "ParagraphBlock" else UnknownBlock)(
                    confidence_score=n.get("confidence_score", 1.0),
                    inlines=inlines,
                )
                p.id = n.get("id", p.id)
                _restore_layout(p, n)
                # Old OCR fallback blocks could store a truncated model response
                # as one line. Its printed geometry and translations were made
                # from the payload, so discard those derived values on recovery.
                if (p.metadata.get("ocr_source") == "vision-agent"
                        and p.metadata.get("ocr_geometry") == "page"
                        and len(p.inlines) == 1 and len(p.inlines[0].spans) == 1):
                    span = p.inlines[0].spans[0]
                    recovered = recover_truncated_ocr_text(span.text)
                    if recovered is not None:
                        span.text = recovered
                        p.metadata = {k: v for k, v in p.metadata.items() if k not in ("printed_lines", "translations")}
                return p
            elif t == "CodeBlock":
                cb = CodeBlock(
                    code_text=n.get("text", ""),
                    programming_language=n.get("programming_language"),
                    has_line_numbers=n.get("has_line_numbers", False),
                    confidence_score=n.get("confidence_score", 1.0),
                )
                cb.id = n.get("id", cb.id)
                _restore_layout(cb, n)
                return cb
            elif t == "BlankPageBlock":
                bp = BlankPageBlock(confidence_score=1.0)
                bp.id = n.get("id", bp.id)
                _restore_layout(bp, n)
                return bp
            elif t == "TitlePageBlock":
                tp = TitlePageBlock(
                    book_title=n.get("book_title", ""),
                    authors=n.get("authors", []),
                    publisher=n.get("publisher", ""),
                    page_role=n.get("page_role", "title"),
                    confidence_score=n.get("confidence_score", 1.0),
                )
                tp.id = n.get("id", tp.id)
                text = n.get("text", "")
                # A title page is drawn line by line — its arrangement is what
                # makes it one (RFC 0021 §5.4); keep the lines' boxes.
                restored = _restore_lines(n)
                if restored is not None:
                    tp.inlines = restored
                elif text:
                    tp.inlines = [TextLineInline(spans=[StyledTextSpan(text=text)])]
                _restore_layout(tp, n)
                return tp
            elif t == "DiagramBlock":
                dg = DiagramBlock(
                    caption_text=n.get("caption_text", ""),
                    labels=n.get("labels", []),
                    confidence_score=n.get("confidence_score", 1.0),
                )
                dg.id = n.get("id", dg.id)
                _restore_layout(dg, n)
                return dg
            elif t == "FigureBlock":
                fb = FigureBlock(
                    image_uri=n.get("image_uri", ""),
                    confidence_score=n.get("confidence_score", 1.0),
                )
                fb.id = n.get("id", fb.id)
                _restore_layout(fb, n)
                return fb
            elif t == "FormulaBlock":
                fm = FormulaBlock(
                    latex_expression=n.get("text", ""),
                    confidence_score=n.get("confidence_score", 1.0),
                )
                fm.id = n.get("id", fm.id)
                _restore_layout(fm, n)
                return fm
            elif t == "CaptionBlock":
                cap = CaptionBlock(
                    caption_text=n.get("text", ""),
                    target_type=n.get("target_type", ""),
                    label_number=n.get("label_number"),
                    target_block_id=n.get("target_block_id"),
                    confidence_score=n.get("confidence_score", 1.0),
                )
                cap.id = n.get("id", cap.id)
                _restore_layout(cap, n)
                return cap
            elif t == "BibEntryBlock":
                be = BibEntryBlock(
                    cite_key=n.get("cite_key", ""),
                    authors=list(n.get("authors", []) or []),
                    year=n.get("year"),
                    title=n.get("title", ""),
                    raw_text=n.get("text", ""),
                    confidence_score=n.get("confidence_score", 1.0),
                )
                be.id = n.get("id", be.id)
                _restore_layout(be, n)
                return be
            elif t == "FootnoteBlock":
                fn = FootnoteBlock(
                    marker=n.get("marker", ""),
                    footnote_number=n.get("footnote_number"),
                    text=n.get("text", ""),
                    ref_block_ids=list(n.get("ref_block_ids", []) or []),
                    confidence_score=n.get("confidence_score", 1.0),
                )
                fn.id = n.get("id", fn.id)
                _restore_layout(fn, n)
                return fn
            elif t == "CalloutBlock":
                cb = CalloutBlock(
                    kind=n.get("kind", "note"),
                    severity=n.get("severity", "info"),
                    label=n.get("label", ""),
                    content=[rebuild_node(b) for b in n.get("content", [])],
                    confidence_score=n.get("confidence_score", 1.0),
                )
                cb.id = n.get("id", cb.id)
                _restore_layout(cb, n)
                return cb
            elif t == "TocEntryBlock":
                te = TocEntryBlock(
                    entry_text=n.get("text", ""),
                    chapter_number=n.get("chapter_number"),
                    page_label=n.get("page_label"),
                    level=n.get("level"),
                    target_page=n.get("target_page"),
                    anchor_id=n.get("anchor_id"),
                    confidence_score=n.get("confidence_score", 1.0),
                )
                te.id = n.get("id", te.id)
                _restore_layout(te, n)
                return te
            elif t == "ListBlock":
                items: List[ListItemBlock] = []
                for it in n.get("items", []):
                    li = ListItemBlock(
                        marker=it.get("marker", ""),
                        content=[rebuild_node(b) for b in it.get("content", [])],
                    )
                    li.id = it.get("id", li.id)
                    items.append(li)
                lb = ListBlock(
                    list_style=n.get("list_style", "bullet"),
                    items=items,
                    confidence_score=n.get("confidence_score", 1.0),
                )
                lb.id = n.get("id", lb.id)
                _restore_layout(lb, n)
                return lb
            elif t == "TableBlock":
                if "_grid" in n:
                    grid = [[rebuild_node(cell) for cell in row] for row in n["_grid"]]
                else:
                    grid = [[TableCell(content=[ParagraphBlock(
                        inlines=[TextLineInline(spans=[StyledTextSpan(text=text)])]
                    )]) for text in row] for row in n.get("rows", [])]
                shape = n.get("_table_shape") or {}
                tb = TableBlock(
                    grid=grid, confidence_score=n.get("confidence_score", 1.0),
                    row_count=shape.get("row_count", len(grid)),
                    column_count=shape.get("column_count", max(map(len, grid), default=0)),
                    caption_id=shape.get("caption_id"),
                    span_map={tuple(position): tuple(origin) for position, origin in shape.get("span_map", [])},
                )
                tb.id = n.get("id", tb.id)
                _restore_layout(tb, n)
                return tb
            elif t == "TableCell":
                cell = TableCell(
                    id=n["id"], content=[rebuild_node(child) for child in n.get("content", [])],
                    row_span=n.get("row_span", 1), col_span=n.get("col_span", 1),
                    border_top=n.get("border_top", False), border_right=n.get("border_right", False),
                    border_bottom=n.get("border_bottom", False), border_left=n.get("border_left", False),
                    confidence_score=n.get("confidence_score", 1.0),
                )
                _restore_layout(cell, n)
                return cell
            elif t == "EphemeraBlock":
                eb = EphemeraBlock(
                    ephemera_type=n.get("ephemera_type", "header"),
                    repeated_text=n.get("repeated_text", n.get("text", "")),
                    confidence_score=n.get("confidence_score", 1.0),
                )
                eb.id = n.get("id", eb.id)
                _restore_layout(eb, n)
                return eb
            elif t == "AlgorithmBlock":
                ab = AlgorithmBlock(
                    algorithm_name=n.get("algorithm_name", ""),
                    algorithm_number=n.get("algorithm_number"),
                    pseudocode=n.get("pseudocode", ""),
                    confidence_score=n.get("confidence_score", 1.0),
                )
                ab.id = n.get("id", ab.id)
                _restore_layout(ab, n)
                return ab
            elif t == "SidebarBlock":
                content = [rebuild_node(c) for c in n.get("content", [])]
                sb = SidebarBlock(
                    sidebar_type=n.get("sidebar_type", "note"),
                    content=content,
                    confidence_score=n.get("confidence_score", 1.0),
                )
                sb.id = n.get("id", sb.id)
                _restore_layout(sb, n)
                return sb
            elif t == "IndexEntryBlock":
                subs = [
                    IndexEntryBlock(
                        term=s.get("term", ""),
                        page_refs=s.get("page_refs", []),
                    )
                    for s in n.get("subentries", [])
                ]
                ie = IndexEntryBlock(
                    term=n.get("term", ""),
                    page_refs=n.get("page_refs", []),
                    subentries=subs,
                    confidence_score=n.get("confidence_score", 1.0),
                )
                ie.id = n.get("id", ie.id)
                _restore_layout(ie, n)
                return ie
            return ContainerUnit(title=n.get("title", "unknown"))

        doc = KnowledgeDocument(
            title=data.get("title", ""),
            source_uri=data.get("_source_uri", data.get("source_uri", "")),
            source_type=data.get("_source_type", data.get("source_type", "pdf")),
            metadata={
                **(data.get("_translation_metadata") or {}),
                "page_count": data.get("page_count", 0),
                # Without them the editor falls back to drawing every page as A4.
                **({"page_sizes_pt": data["page_sizes_pt"]} if data.get("page_sizes_pt") else {}),
            },
        )
        if data.get("_source_sha256"):
            doc.provenance_info = ProvenanceInfo(
                adapter_name=data.get("_source_adapter", "pdf"),
                extraction_timestamp_utc=data.get("_source_extracted_at", ""),
                source_sha256=data["_source_sha256"],
            )
        for c in data.get("containers", []):
            doc.root_containers.append(rebuild_node(c))

        from src.krm.models import (
            TheoremSpec, ProofSpec, ExampleSpec, RemarkSpec,
            DefinitionSpec, InstructionSpec, WarningSpec,
        )
        _SU_MAP = {
            "TheoremSpec": TheoremSpec, "ProofSpec": ProofSpec,
            "ExampleSpec": ExampleSpec, "RemarkSpec": RemarkSpec,
            "DefinitionSpec": DefinitionSpec, "InstructionSpec": InstructionSpec,
            "WarningSpec": WarningSpec,
        }
        for su_data in data.get("semantic_units", []):
            cls = _SU_MAP.get(su_data.get("kind", ""))
            if cls is None:
                continue
            kwargs: Dict[str, Any] = {"target_block_id": su_data.get("target_block_id", "")}
            for field_name in ("statement_type", "name", "number", "proved_statement_id",
                               "term", "definition_text", "severity", "message_text",
                               "architecture_or_platform", "mnemonic_or_function",
                               "operands_or_arguments", "affected_flags_or_state"):
                if field_name in su_data:
                    kwargs[field_name] = su_data[field_name]
            try:
                spec = cls(**kwargs)
                spec.id = su_data.get("id", spec.id)
                doc.semantic_units.append(spec)
            except TypeError:
                pass

        from src.assembler.translator import discard_translation_commentary

        discard_translation_commentary(doc)
        return doc

    _docs_dir = os.path.join(os.environ.get("KAE_DATA_DIR", ".kae"), "docs")
    os.makedirs(_docs_dir, exist_ok=True)

    # RFC 0013 §2: L0 is an in-memory LRU, not "every document ever processed".
    docs_store = DocStore(
        _docs_dir,
        _rebuild_document,
        int(os.environ.get("KAE_DOCS_CACHE_SIZE", "48")),
    )
    graphs_store: Any = BoundedLRU(int(os.environ.get("KAE_GRAPHS_CACHE_SIZE", "24")))
    graph_rebuilding: set[str] = set()
    progress_store: Any = BoundedLRU(int(os.environ.get("KAE_PROGRESS_CACHE_SIZE", "512")))

    def _infer_target_lang(job_id: str) -> str:
        """Best-effort: read target_lang from book.json, fall back to 'Russian'."""
        book_json = os.path.join(_job_dir(job_id), "book.json")
        if os.path.isfile(book_json):
            try:
                with open(book_json) as f:
                    data = json.load(f)
                lang = data.get("target_lang", "")
                if lang:
                    return lang
            except Exception as exc:
                logging.getLogger(__name__).debug("Document language hint could not be read (%s)", type(exc).__name__)
        return "Russian"

    # Imports a restart cut short: what is saved of them is the adapter's
    # output, before any analyzer ran.
    INTERRUPTED = "Обработка прервана перезапуском сервера; загрузите документ заново"
    interrupted_imports: set = set()

    def _mark_import_interrupted(job_id: str) -> None:
        job_manager.update_status(job_id, JobStatus.FAILED, error=INTERRUPTED)
        interrupted_imports.add(job_id)
        progress_store[job_id] = {
            "step": 0, "total": 1, "stage": INTERRUPTED, "error": INTERRUPTED,
        }

    def _settled_doc(job_id: str) -> KnowledgeDocument:
        """The job's document once its import is over; 409 while it is not.

        The import puts the parsed document in the store before the pipeline
        runs over it, in another thread. Read then, every block was still an
        UnknownBlock, and the editor - which polls the job's progress while
        the result answers an error - took it for the finished result and
        never reloaded it. Written then, it raced the analyzers.
        """
        job = job_manager.get_job(job_id)
        if job is not None and job.status == JobStatus.RUNNING:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=f"Job '{job_id}' is still being imported",
            )
        if job_id in interrupted_imports:
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=INTERRUPTED)
        doc = docs_store.get(job_id)
        if doc is None:
            raise HTTPException(status_code=404, detail=f"No document for job '{job_id}'")
        return doc

    def _persist_doc(job_id: str, doc: KnowledgeDocument, analyzed: bool = True) -> None:
        safe_job_id = os.path.basename(job_id)
        if not safe_job_id or safe_job_id in (".", "..") or safe_job_id != job_id:
            raise ValueError(f"Invalid job_id for persistence: {job_id!r}")
        path = os.path.join(_docs_dir, f"{safe_job_id}.json")
        data = _serialize_document(doc, for_storage=True)
        data["_source_uri"] = doc.source_uri
        data["_source_type"] = doc.source_type
        if doc.provenance_info and doc.provenance_info.source_sha256:
            data["_source_sha256"] = doc.provenance_info.source_sha256
            data["_source_adapter"] = doc.provenance_info.adapter_name
            data["_source_extracted_at"] = doc.provenance_info.extraction_timestamp_utc
        # False for the adapter's output saved before the pipeline runs: if
        # the server stops before the analyzed one replaces it, the restart
        # must not take it for a finished document (_load_persisted_docs).
        data["_analyzed"] = analyzed
        job = job_manager.get_job(job_id)
        if job:
            data["_created_at"] = job.created_at
        with NamedTemporaryFile(mode="w", dir=_docs_dir, delete=False) as f:
            tmp_path = f.name
            try:
                json.dump(data, f, default=_krm_json_scalar)
                f.close()
                os.replace(tmp_path, path)
            finally:
                if os.path.exists(tmp_path):
                    os.unlink(tmp_path)

    def _load_persisted_docs() -> None:
        """Restore job *records* for every persisted document so /jobs listings
        work after a restart. The KRM trees themselves are loaded lazily by
        DocStore on first access — bulk-loading every document a server has ever
        seen is exactly the unbounded growth the L0 LRU is meant to avoid."""
        for fname in os.listdir(_docs_dir):
            if not fname.endswith(".json"):
                continue
            job_id = fname[:-5]
            if job_manager.get_job(job_id):
                continue
            try:
                with open(os.path.join(_docs_dir, fname)) as f:
                    data = json.load(f)
                analyzed = data.get("_analyzed", True)  # older saves: finished ones
                job_manager.restore_job(
                    job_id, data.get("_source_uri", ""),
                    "COMPLETED" if analyzed else "FAILED",
                    created_at=data.get("_created_at", ""),
                )
                if not analyzed:
                    _mark_import_interrupted(job_id)
            except Exception:
                logging.getLogger(__name__).exception(
                    "Failed to restore job record for '%s'; skipping", job_id
                )

    def _restore_import_job(payload: Dict[str, Any], created_at: str = "") -> JobRecord:
        job_id = payload["job_id"]
        job = job_manager.get_job(job_id)
        if job is not None and job_id not in interrupted_imports:
            return job
        source_uri = payload.get("source_uri")
        if not source_uri:  # Jobs queued before the source URI was included.
            if "file_path" in payload:
                source_uri = "upload://" + os.path.basename(payload["file_path"])
            else:
                source_uri = f"sep://{payload['provider_id']}/{payload['file_id'].lstrip('/')}"
        interrupted_imports.discard(job_id)
        progress_store[job_id] = {"step": 0, "total": 10, "stage": "В очереди pyjobkit..."}
        return job_manager.restore_job(
            job_id, source_uri, "RUNNING", created_at=payload.get("created_at") or created_at,
        )

    async def _restore_pending_jobs() -> None:
        for task in await pyjobkit_bridge.pending_jobs("import_upload", "import_sep", "translate"):
            payload = task["payload"]
            if task["kind"] == "translate":
                job_id = payload["job_id"]
                if (
                    task["status"] == "queued"
                    and job_id not in translation_runs
                    and job_manager.get_job(job_id) is not None
                ):
                    translation_runs[job_id] = threading.Event()
                    translation_task_ids[job_id] = task["id"]
            else:
                job = _restore_import_job(payload, task["created_at"])
                # Running imports have spent their one attempt. The previous
                # process lost its work, even if its SQLite lease is still valid.
                if task["status"] == "running" and job.status != JobStatus.COMPLETED:
                    _mark_import_interrupted(job.job_id)

    async def _queue_import(job: JobRecord, kind: str, **inputs: Any) -> None:
        job_manager.update_status(job.job_id, JobStatus.RUNNING)
        progress_store[job.job_id] = {"step": 0, "total": 10, "stage": "В очереди pyjobkit..."}
        try:
            await pyjobkit_bridge.submit_kae_job(
                job_type=kind,
                payload={
                    "job_id": job.job_id,
                    "source_uri": job.source_uri,
                    "created_at": job.created_at,
                    **inputs,
                },
                priority=80,
                max_attempts=1,
                timeout_s=7200,
                tags=[f"doc:{job.job_id}", "import"],
            )
        except Exception as exc:
            _fail_import(job.job_id, exc)
            raise

    @app.post(
        "/api/v1/documents/upload",
        response_model=DocumentUploadResponse,
        status_code=status.HTTP_201_CREATED,
    )
    async def upload_document(
        payload: Optional[DocumentUploadRequest] = None,
        file: Optional[UploadFile] = File(None),
        request: Request = None,  # type: ignore[assignment]
    ) -> DocumentUploadResponse:
        """
        Uploads a document or text payload and initializes a processing Job.

        For PDF/supported files: saves the file, then parses via the appropriate
        adapter and runs the full analyzer pipeline in background.
        For text payloads: creates a simple document synchronously.
        """
        if payload is None and file is None and request is not None:
            payload = await _json_payload(request)
        source_uri = "upload://file.txt"
        raw_bytes: Optional[bytes] = None
        tmp_upload_path: Optional[str] = None
        upload_size = 0

        try:
            if file is not None and file.filename:
                # The name it is saved under below: "../../x.pdf" stays x.pdf in
                # the job's directory, and the uri named the path, which
                # resolve_source_path then followed out of it.
                import tempfile
                max_upload = int(os.environ.get("KAE_MAX_UPLOAD_BYTES", str(256 * 1024 * 1024)))
                name = os.path.basename(file.filename.replace("\\", "/"))
                if "\x00" in name or not name or name in (".", ".."):
                    raise HTTPException(
                        status_code=status.HTTP_400_BAD_REQUEST,
                        detail="Invalid upload filename",
                    )
                source_uri = f"upload://{name}"
                os.makedirs(kae_ssd_path, exist_ok=True)
                with tempfile.NamedTemporaryFile(
                    dir=kae_ssd_path, prefix=".upload-", suffix=".tmp", delete=False
                ) as tmp_fh:
                    tmp_upload_path = tmp_fh.name
                    while True:
                        chunk = await file.read(min(1024 * 1024, max_upload - upload_size + 1))
                        if not chunk:
                            break
                        upload_size += len(chunk)
                        if upload_size > max_upload:
                            raise HTTPException(
                                status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                                detail="Upload exceeds maximum allowed size",
                            )
                        tmp_fh.write(chunk)
            elif payload is not None and payload.source_uri:
                source_uri = payload.source_uri

            ext = ""
            if "." in source_uri:
                ext = source_uri.rsplit(".", 1)[1].lower()

            if tmp_upload_path is not None and upload_size > 0 and ext and adapter_registry.get_adapter_for_extension(ext):
                job = job_manager.create_job(source_uri=source_uri)
                upload_dir = os.path.join(kae_ssd_path, job.job_id)
                os.makedirs(upload_dir, exist_ok=True)
                filename = os.path.basename(source_uri.replace("upload://", ""))
                saved_path = os.path.join(upload_dir, filename)
                os.replace(tmp_upload_path, saved_path)
                tmp_upload_path = None
                try:
                    await _queue_import(job, "import_upload", file_path=saved_path, ext=ext)
                except BaseException:
                    import shutil
                    job_manager._jobs.pop(job.job_id, None)
                    shutil.rmtree(upload_dir, ignore_errors=True)
                    raise

                return DocumentUploadResponse(
                    job_id=job.job_id,
                    status="PROCESSING",
                    source_uri=job.source_uri,
                )

            if tmp_upload_path is not None and upload_size > 0:
                with open(tmp_upload_path, "rb") as fh:
                    raw_bytes = fh.read()
        finally:
            if tmp_upload_path is not None:
                try:
                    os.unlink(tmp_upload_path)
                except OSError:
                    pass

        job = job_manager.create_job(source_uri=source_uri)

        doc = KnowledgeDocument(source_uri=source_uri)
        container = ContainerUnit(title="Root Section", level=1)
        content_text = payload.content if (payload and payload.content) else ""
        if raw_bytes and not content_text:
            content_text = raw_bytes.decode("utf-8", errors="replace")
        if not content_text:
            content_text = ""
        if content_text:
            # Text pasted in as it is, read off nothing: it goes to a human
            # (HITL, RFC 0016). The doubt is its extraction's - confidence
            # is the lesser of extraction and classification, and set on the
            # result alone it was gone once the text was classified.
            paragraph = ParagraphBlock(
                extraction_confidence=0.5,
                confidence_score=0.5,
                inlines=[TextLineInline(spans=[StyledTextSpan(text=content_text)])]
            )
            container.children.append(paragraph)
        doc.root_containers.append(container)

        docs_store[job.job_id] = doc
        _persist_doc(job.job_id, doc)

        rg = ReadingGraph()
        kg = KnowledgeGraph()
        await asyncio.get_running_loop().run_in_executor(
            None,
            lambda: PipelineRunner(create_configured_pipeline()).execute(doc, rg, kg),
        )
        graphs_store[job.job_id] = {"rg": rg, "kg": kg}
        hitl_manager.flag_low_confidence_nodes(doc, threshold=0.80)
        job_manager.update_status(job.job_id, JobStatus.COMPLETED)

        return DocumentUploadResponse(
            job_id=job.job_id,
            status=job.status.value,
            source_uri=job.source_uri,
        )

    @app.get(
        "/api/v1/jobs/{job_id}/status",
        response_model=JobStatusResponse,
    )
    async def get_job_status(job_id: str) -> JobStatusResponse:
        """
        Retrieves job status and metadata by job_id.
        """
        job = job_manager.get_job(job_id)
        if job is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Job with ID '{job_id}' not found",
            )

        return JobStatusResponse(
            job_id=job.job_id,
            status=job.status.value,
            source_uri=job.source_uri,
            created_at=job.created_at,
            updated_at=job.updated_at,
            error_message=job.error_message,
        )

    @app.get(
        "/api/v1/hitl/pending",
        response_model=List[HITLTaskResponse],
    )
    async def get_pending_hitl_tasks() -> List[HITLTaskResponse]:
        """
        Retrieves list of tasks requiring human verification/correction.
        """
        pending: List[HITLTaskResponse] = []
        for task in hitl_manager._tasks.values():
            if task.status == CorrectionStatus.PENDING_HUMAN_REVIEW:
                pending.append(
                    HITLTaskResponse(
                        task_id=task.task_id,
                        target_krm_id=task.target_krm_id,
                        current_confidence=task.current_confidence,
                        status=task.status.value,
                        suggested_fix=task.suggested_fix,
                        reviewer_id=task.reviewer_id,
                    )
                )
        return pending

    @app.post(
        "/api/v1/hitl/correct",
        response_model=HumanCorrectionResponse,
    )
    async def submit_human_correction(
        body: HumanCorrectionRequest,
    ) -> HumanCorrectionResponse:
        """
        Submits human correction for a flagged HITL task item.
        """
        task = hitl_manager.get_task(body.task_id)
        if task is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"HITL task with ID '{body.task_id}' not found",
            )

        # Find document containing target KRM node
        target_job_id: Optional[str] = None
        target_doc: Optional[KnowledgeDocument] = None
        for doc_job_id, doc in docs_store.items():
            if hitl_manager._find_node_by_id(doc, task.target_krm_id) is not None:
                target_job_id = doc_job_id
                target_doc = doc
                break

        if target_doc is None or target_job_id is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Document containing KRM node '{task.target_krm_id}' not found",
            )

        try:
            hitl_manager.apply_human_correction(
                doc=target_doc,
                task_id=body.task_id,
                correction_payload=body.correction_payload,
                reviewer_id=body.reviewer_id,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        _persist_doc(target_job_id, target_doc)

        audit_logger.log("HITL_CORRECTION", body.reviewer_id, {
            "task_id": body.task_id,
            "target_krm_id": task.target_krm_id,
            "status": task.status.value,
        })

        return HumanCorrectionResponse(
            status=task.status.value,
            task_id=task.task_id,
            reviewer_id=body.reviewer_id,
        )

    @app.get(
        "/api/v1/graph/{job_id}",
        response_model=GraphVisualizationResponse,
    )
    async def get_graph_visualization(job_id: str) -> GraphVisualizationResponse:
        """
        Retrieves Knowledge Graph (KG) and Reading Graph (RG) visualization payloads for job_id.
        """
        job = job_manager.get_job(job_id)
        if job is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Job with ID '{job_id}' not found",
            )

        graphs = graphs_store.get(job_id, {})
        # Lazy rebuild: graphs live only in memory and are lost on restart.
        # Never race an in-progress import pipeline on the same mutable doc.
        if (
            ("kg" not in graphs or "rg" not in graphs)
            and job.status != JobStatus.RUNNING
            and job_id not in interrupted_imports
            and job_id not in graph_rebuilding
        ):
            doc = docs_store.get(job_id)
            if doc is not None:
                graph_rebuilding.add(job_id)
                try:
                    import copy as _copy
                    doc_copy = _copy.deepcopy(doc)
                    rg = ReadingGraph()
                    kg = KnowledgeGraph()
                    await asyncio.get_running_loop().run_in_executor(
                        None,
                        lambda: PipelineRunner(create_configured_pipeline()).execute(doc_copy, rg, kg),
                    )
                    from src.assembler.diagram_reconstructor import sync_diagram_model_to_kg
                    for diag_node in _collect_diagrams(doc_copy):
                        diag_model = (getattr(diag_node, "metadata", None) or {}).get("diagram_model")
                        if isinstance(diag_model, dict):
                            sync_diagram_model_to_kg(diag_node, diag_model, kg)
                    graphs = {"rg": rg, "kg": kg}
                    graphs_store[job_id] = graphs
                except Exception:
                    logging.exception("Failed to rebuild graphs for job %s", job_id)
                finally:
                    graph_rebuilding.discard(job_id)

        kg_data = graphs["kg"].to_json_dict() if "kg" in graphs else {"graph_version": "1.0.0", "entities": [], "edges": []}
        rg_data = graphs["rg"].to_json_dict() if "rg" in graphs else {"graph_version": "1.0.0", "edges": []}

        return GraphVisualizationResponse(
            job_id=job_id,
            knowledge_graph=kg_data,
            reading_graph=rg_data,
        )

    # --- SEP REST API Endpoints ---

    @app.get(
        "/api/v1/sep/providers",
        response_model=List[SEPProviderResponse],
    )
    async def list_sep_providers() -> List[SEPProviderResponse]:
        """
        Lists all configured Storage Endpoint Providers (SEP).
        """
        configs = sep_manager.list_configured_providers()
        return [
            SEPProviderResponse(
                provider_id=c.provider_id,
                name=c.name,
                sep_type=c.sep_type.value,
                is_active=c.is_active,
            )
            for c in configs
        ]

    @app.post(
        "/api/v1/sep/providers",
        response_model=SEPProviderResponse,
        status_code=status.HTTP_201_CREATED,
    )
    async def create_sep_provider(
        req: SEPProviderCreateRequest,
    ) -> SEPProviderResponse:
        """
        Registers and configures a new Storage Endpoint Provider.
        """
        try:
            sep_type = SEPType(req.sep_type)
        except ValueError:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Invalid sep_type '{req.sep_type}'. Must be one of {[e.value for e in SEPType]}",
            )

        config = SEPConfig(
            name=req.name,
            sep_type=sep_type,
            credentials=req.credentials,
            options=req.options,
        )

        try:
            sep_manager.register_provider(config)
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=str(exc),
            ) from exc

        return SEPProviderResponse(
            provider_id=config.provider_id,
            name=config.name,
            sep_type=config.sep_type.value,
            is_active=config.is_active,
        )

    @app.get(
        "/api/v1/sep/providers/{provider_id}/browse",
        response_model=List[RemoteFileItemResponse],
    )
    async def browse_sep_provider(
        provider_id: str,
        folder_path: str = Query("/", alias="path"),
    ) -> List[RemoteFileItemResponse]:
        """
        Browses file tree / list directory for a configured SEP provider.
        """
        try:
            provider = sep_manager.get_provider(provider_id)
        except KeyError:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"SEP Provider with ID '{provider_id}' not found",
            )

        items = await provider.list_directory(folder_path=folder_path)

        return [
            RemoteFileItemResponse(
                file_id=item.file_id,
                name=item.name,
                is_directory=item.is_directory,
                size_bytes=item.size_bytes,
                mime_type=item.mime_type,
                path=item.path,
                modified_at_utc=item.modified_at_utc,
            )
            for item in items
        ]

    def _fail_import(job_id: str, error: Exception) -> None:
        job_manager.update_status(job_id, JobStatus.FAILED, error=str(error))
        progress_store[job_id] = {"step": 0, "total": 1, "stage": "error", "error": str(error)}

    async def _run_pipeline_background(
        job: Any,
        file_stream: BinaryIO,
        ext: str,
    ) -> None:
        """Background task: parse file via adapter and run analyzer pipeline."""
        job_id = job.job_id
        try:
            adapter = adapter_registry.get_adapter_for_extension(ext)
            if not adapter:
                raise ValueError(f"No adapter for .{ext}")
            # RFC 0019 §3: hold new heavy work when the host is over 85% RAM
            # (parsing + pipeline + LLM can OOM a 3 GB box). Bounded wait, then
            # proceed rather than fail the job.
            if not ResourceGuard.check_memory_available():
                progress_store[job_id] = {
                    "step": 0, "total": 10, "stage": "Ожидание памяти...",
                }
                await ResourceGuard.wait_for_memory()

            progress_store[job_id] = {"step": 1, "total": 10, "stage": "Парсинг PDF..."}
            loop = asyncio.get_running_loop()
            doc = await loop.run_in_executor(
                None, adapter.parse, file_stream, job.source_uri
            )
            docs_store[job_id] = doc
            _persist_doc(job_id, doc, analyzed=False)

            progress_store[job_id] = {"step": 2, "total": 10, "stage": "Запуск анализаторов..."}

            rg = ReadingGraph()
            kg = KnowledgeGraph()
            pipeline_analyzers = await loop.run_in_executor(
                None, create_configured_pipeline
            )
            pipeline = PipelineRunner(pipeline_analyzers)

            def on_progress(step: int, total: int, name: str) -> None:
                current_step = 2 + step
                total_steps = 2 + total
                stage = name if name != "done" else "Завершение..."
                progress_store[job_id] = {
                    "step": current_step,
                    "total": total_steps,
                    "stage": stage,
                    "analyzer": name,
                }
                coro = pyjobkit_bridge.publish_event({
                    "event": "job_progress", "job_id": job_id,
                    "job_type": stage, "progress": current_step / total_steps,
                    "status": "RUNNING", "stage": stage,
                })
                try:
                    fut = asyncio.run_coroutine_threadsafe(coro, loop)
                    fut.add_done_callback(
                        lambda f: logging.getLogger(__name__).debug("progress publish failed: %s", f.exception())
                        if not f.cancelled() and f.exception() else None
                    )
                except RuntimeError:
                    coro.close()

            await loop.run_in_executor(
                None, lambda: pipeline.execute(doc, rg, kg, on_progress=on_progress)
            )
            graphs_store[job_id] = {"rg": rg, "kg": kg}
            hitl_manager.flag_low_confidence_nodes(doc, threshold=0.80)
            _persist_doc(job_id, doc)

            audit_logger.log("DOCUMENT_IMPORTED", "system", {
                "job_id": job_id, "source_uri": job.source_uri,
            })
            audit_logger.log("PIPELINE_EXECUTED", "system", {
                "job_id": job_id,
                "analyzers": [a.manifest.name for a in pipeline_analyzers],
            })

            job_manager.update_status(job_id, JobStatus.COMPLETED)
            progress_store[job_id] = {"step": 10, "total": 10, "stage": "done"}
        except Exception as parse_err:
            logging.getLogger(__name__).exception("Import failed for %s", job_id)
            doc = KnowledgeDocument(source_uri=job.source_uri)
            container = ContainerUnit(title="Parse Error", level=1)
            container.children.append(
                ParagraphBlock(
                    inlines=[TextLineInline(spans=[StyledTextSpan(text=f"Parse error: {parse_err}")])],
                )
            )
            doc.root_containers.append(container)
            docs_store[job_id] = doc
            raise
        finally:
            try:
                file_stream.close()
            except Exception as exc:
                logging.getLogger(__name__).debug("Imported file could not be closed (%s)", type(exc).__name__)

    @app.post(
        "/api/v1/sep/providers/{provider_id}/import",
        response_model=SEPImportResponse,
        status_code=status.HTTP_201_CREATED,
    )
    async def import_from_sep_provider(
        provider_id: str,
        body: SEPImportRequest,
    ) -> SEPImportResponse:
        """
        Imports selected file from SEP provider into KAE JobManager.
        Returns immediately with PROCESSING status; work continues in background.
        """
        try:
            job = await sep_manager.import_file_to_kae(
                provider_id=provider_id,
                file_id=body.file_id,
                job_manager=job_manager,
            )
        except KeyError:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"SEP Provider with ID '{provider_id}' not found",
            )
        except Exception as exc:
            logging.getLogger(__name__).warning("SEP import failed for provider %s: %s", provider_id, type(exc).__name__)
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Failed to import file from SEP provider",
            ) from exc

        ext = os.path.splitext(body.file_id)[1].lstrip(".")
        await _queue_import(
            job, "import_sep", provider_id=provider_id, file_id=body.file_id, ext=ext,
        )

        return SEPImportResponse(
            job_id=job.job_id,
            status="PROCESSING",
            source_uri=job.source_uri,
        )

    @app.get("/api/v1/jobs/{job_id}/progress")
    async def get_job_progress(job_id: str) -> Dict[str, Any]:
        job = job_manager.get_job(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Job not found")
        progress = progress_store.get(job_id, {})
        return {
            "job_id": job_id,
            "status": job.status.value,
            "step": progress.get("step", 0),
            "total": progress.get("total", 1),
            "stage": progress.get("stage", ""),
            "error": progress.get("error"),
        }

    # --- Document & Job Result Endpoints ---

    def _avg_confidence(doc: KnowledgeDocument) -> float:
        """Mean confidence over the leaves that carry one.

        Containers have no meaningful score of their own, so averaging them in
        would drag the number toward 1.0 and hide exactly what it is for.
        """
        scores: List[float] = []

        def walk(node: Any) -> None:
            kids = getattr(node, "children", None)
            if kids:
                for c in kids:
                    walk(c)
                return
            if getattr(node, "is_tombstoned", False):
                return
            cs = getattr(node, "confidence_score", None)
            if isinstance(cs, (int, float)):
                scores.append(float(cs))

        for c in doc.root_containers:
            walk(c)
        return round(sum(scores) / len(scores), 3) if scores else 0.0

    @app.get("/api/v1/documents")
    async def list_documents() -> List[Dict[str, Any]]:
        results: List[Dict[str, Any]] = []
        for job_id, doc in docs_store.items():
            job = job_manager.get_job(job_id)
            node_count = _count_nodes(doc)
            prog = progress_store.get(job_id) or {}
            step, total = prog.get("step", 0), prog.get("total", 0)
            results.append({
                "job_id": job_id,
                "title": doc.title or "Untitled",
                "source_uri": doc.source_uri,
                "status": job.status.value if job else "UNKNOWN",
                "created_at": job.created_at if job else "",
                "updated_at": job.updated_at if job else "",
                "node_count": node_count,
                "page_count": doc.metadata.get("page_count", 0) if doc.metadata else 0,
                # Real numbers: the dashboard used to hardcode 1.0 for both, so
                # every document showed "Avg Conf: 100%" and a progress bar that
                # sat at 0% until it jumped to 100%.
                "confidence_avg": _avg_confidence(doc),
                "progress": (step / total) if total else 0.0,
                "stage": prog.get("stage", ""),
            })
        return results

    @app.get("/api/v1/jobs/{job_id}/result")
    async def get_job_result(job_id: str) -> Dict[str, Any]:
        doc = _settled_doc(job_id)
        return _serialize_document(doc)

    @app.get("/api/v1/jobs/{job_id}/pages")
    async def get_page_layout(job_id: str) -> Dict[str, Any]:
        """Per-page render strategy for the editor (RFC 0021 §3).

        The positional-vs-reflow rule lives in the assembler; the editor reads
        the decision from here instead of holding a second implementation that
        could drift out of step with the one that builds the PDF.
        """
        doc = _settled_doc(job_id)
        if not (doc.metadata or {}).get("page_sizes_pt"):
            # Processed before the adapter recorded page sizes: read them from
            # the source — without them the editor draws every page as A4.
            try:
                pdf = await _open_source_pdf(job_id, doc)
                try:
                    doc.metadata["page_sizes_pt"] = [
                        [round(float(p.rect.width), 2), round(float(p.rect.height), 2)]
                        for p in pdf
                    ]
                finally:
                    pdf.close()
            except HTTPException:
                pass  # no source to read — the layout still stands without sizes
        from src.assembler.page_assembler import page_layout_map
        return {"job_id": job_id, "pages": page_layout_map(doc)}

    async def _open_source_pdf(job_id: str, doc: KnowledgeDocument) -> Any:
        """Open the source PDF for a job, supporting both upload:// and sep:// URIs."""
        import pymupdf as fitz
        source_uri = doc.source_uri or ""

        if source_uri.startswith("upload://"):
            # The stored uri keeps the raw client filename. basename() it and
            # confirm the resolved path stays under the SSD root — otherwise a
            # file uploaded as "../../etc/whatever" would let this endpoint
            # open any PDF on the host.
            filename = os.path.basename(source_uri[len("upload://"):])
            ssd_root = os.path.realpath(kae_ssd_path)
            pdf_path = os.path.realpath(os.path.join(kae_ssd_path, job_id, filename))
            if (os.path.commonpath([ssd_root, pdf_path]) != ssd_root
                    or not os.path.isfile(pdf_path)):
                raise HTTPException(status_code=404, detail="Uploaded PDF not found on disk")
            return fitz.open(pdf_path)

        if source_uri.startswith("sep://"):
            parts = source_uri.removeprefix("sep://").split("/", 1)
            if len(parts) != 2:
                raise HTTPException(status_code=400, detail="Invalid source_uri")
            provider_id, file_id = parts
            max_pdf_bytes = int(os.environ.get("KAE_MAX_PDF_BYTES", str(512 * 1024 * 1024)))
            try:
                sep_provider = _resolve_sep_provider(provider_id)
                file_stream = await sep_provider.get_file_stream(file_id)
            except Exception:
                raise HTTPException(status_code=404, detail="Cannot access source file")
            try:
                pdf_bytes = file_stream.read(max_pdf_bytes + 1)
            finally:
                file_stream.close()
            if len(pdf_bytes) > max_pdf_bytes:
                raise HTTPException(status_code=413, detail="PDF exceeds maximum allowed size")
            return fitz.open(stream=pdf_bytes, filetype="pdf")

        raise HTTPException(status_code=400, detail="Unsupported source URI scheme")

    @app.get("/api/v1/jobs/{job_id}/page-image/{page_num}")
    async def get_page_image(job_id: str, page_num: int) -> Response:
        doc = _settled_doc(job_id)
        pdf_doc = await _open_source_pdf(job_id, doc)
        if page_num < 0 or page_num >= len(pdf_doc):
            pdf_doc.close()
            raise HTTPException(status_code=400, detail=f"Page {page_num} out of range")

        def _render() -> bytes:
            try:
                return pdf_doc[page_num].get_pixmap(dpi=100).tobytes("jpeg")
            finally:
                pdf_doc.close()

        img_bytes = await asyncio.to_thread(_render)
        return Response(content=img_bytes, media_type="image/jpeg")

    def _resolve_sep_provider(provider_id: str) -> Any:
        """Provider by id. Ids are regenerated on restart, so if the exact id is
        gone but exactly one provider is registered, use it — with more than one
        there is no safe guess, so fail rather than pick the wrong source."""
        try:
            return sep_manager.get_provider(provider_id)
        except KeyError:
            providers = list(getattr(sep_manager, "_providers", {}).values())
            if len(providers) == 1:
                logging.getLogger(__name__).info(
                    "SEP provider '%s' not found; using the only registered provider",
                    provider_id,
                )
                return providers[0]
            raise

    def _find_node(doc_obj: KnowledgeDocument, node_id: str) -> Optional[Any]:
        stack: list = list(doc_obj.root_containers)
        while stack:
            n = stack.pop()
            if getattr(n, "id", None) == node_id:
                return n
            stack.extend(getattr(n, "children", []) or [])
        return None

    @app.get("/api/v1/jobs/{job_id}/diagram/{block_id}")
    async def get_diagram_image(job_id: str, block_id: str) -> Response:
        """Render a DiagramBlock's source page region as an image (scan crop)."""
        doc = _settled_doc(job_id)
        node = _find_node(doc, block_id)
        if node is None or not isinstance(node, DiagramBlock):
            raise HTTPException(status_code=404, detail="Diagram not found")
        vl = node.visual_layout
        if vl is None or vl.bounding_box is None:
            raise HTTPException(status_code=400, detail="Diagram has no region")
        import pymupdf as fitz
        pdf_doc = await _open_source_pdf(job_id, doc)
        pg = vl.page_or_screen_index
        if pg < 0 or pg >= len(pdf_doc):
            pdf_doc.close()
            raise HTTPException(status_code=400, detail="Page out of range")
        def _render() -> bytes:
            try:
                page = pdf_doc[pg]
                pw, ph = page.rect.width, page.rect.height
                bb = vl.bounding_box
                clip = fitz.Rect(bb.x0 * pw, bb.y0 * ph, bb.x1 * pw, bb.y1 * ph) & page.rect
                if clip.is_empty or clip.width <= 0 or clip.height <= 0:
                    raise HTTPException(status_code=400, detail="Diagram region is empty")
                return page.get_pixmap(clip=clip, dpi=72).tobytes("jpeg", jpg_quality=85)
            finally:
                pdf_doc.close()

        img_bytes = await asyncio.to_thread(_render)
        return Response(content=img_bytes, media_type="image/jpeg")

    class DiagramReconstructRequest(BaseModel):
        target_lang: str = "Russian"
        force: bool = False
        async_mode: bool = False
        page_indices: Optional[List[int]] = None
        preserve_geometry: bool = False

    def _collect_diagrams(doc_obj: KnowledgeDocument) -> List[DiagramBlock]:
        found: List[DiagramBlock] = []
        stack: list = list(doc_obj.root_containers)
        while stack:
            n = stack.pop()
            if getattr(n, "is_tombstoned", False):
                continue
            if isinstance(n, DiagramBlock):
                found.append(n)
            stack.extend(reversed(getattr(n, "children", []) or []))
        return found

    async def _render_diagram_crop_png(
        job_id: str, doc: KnowledgeDocument, node: DiagramBlock, *, dpi: int = 150,
    ) -> bytes:
        vl = node.visual_layout
        if vl is None or vl.bounding_box is None:
            raise HTTPException(status_code=400, detail="Diagram has no region")
        import pymupdf as fitz
        pdf_doc = await _open_source_pdf(job_id, doc)
        pg = vl.page_or_screen_index
        if pg < 0 or pg >= len(pdf_doc):
            pdf_doc.close()
            raise HTTPException(status_code=400, detail="Page out of range")

        def _render() -> bytes:
            try:
                page = pdf_doc[pg]
                pw, ph = page.rect.width, page.rect.height
                bb = vl.bounding_box
                clip = fitz.Rect(bb.x0 * pw, bb.y0 * ph, bb.x1 * pw, bb.y1 * ph)
                return page.get_pixmap(clip=clip, dpi=dpi).tobytes("png")
            finally:
                pdf_doc.close()

        return await asyncio.to_thread(_render)

    @app.post("/api/v1/jobs/{job_id}/diagram/{block_id}/reconstruct")
    async def reconstruct_diagram_endpoint(
        job_id: str,
        block_id: str,
        body: DiagramReconstructRequest = DiagramReconstructRequest(),
    ) -> Dict[str, Any]:
        """Reconstruct a scanned DiagramBlock into a structured schematic, Mermaid, and vector TikZ."""
        from src.assembler.diagram_reconstructor import (
            apply_diagram_label_localization,
            apply_diagram_reconstruction,
            reconstruct_diagram,
        )
        from src.assembler.pinout import is_pinout_caption

        doc = _settled_doc(job_id)
        node = _find_node(doc, block_id)
        if node is None or not isinstance(node, DiagramBlock):
            raise HTTPException(status_code=404, detail="Diagram not found")
        caption = getattr(node, "caption_text", "") or getattr(node, "alt_text", "") or ""
        dpi = 150 if body.preserve_geometry else 225
        if not body.preserve_geometry and is_pinout_caption(caption):
            dpi = 360
        png = await _render_diagram_crop_png(job_id, doc, node, dpi=dpi)
        if body.preserve_geometry:
            from src.assembler.diagram_labels import localize_diagram_labels

            result = await asyncio.to_thread(localize_diagram_labels, node, png, body.target_lang)
            if result is None:
                raise HTTPException(status_code=503, detail="Diagram label translation failed")
            apply_diagram_label_localization(node, body.target_lang, result)
            _persist_doc(job_id, doc)
            return {"status": "localized", "block_id": block_id, **result}
        labels = [
            str(lbl.get("text") or "").strip()
            for lbl in (getattr(node, "labels", None) or [])
            if isinstance(lbl, dict) and str(lbl.get("text") or "").strip()
        ]
        result = await asyncio.to_thread(
            reconstruct_diagram,
            png,
            labels=labels,
            caption=caption,
            target_lang=body.target_lang,
            force=body.force,
            review_topology=True,
        )
        if not result:
            raise HTTPException(
                status_code=503,
                detail="Vision agent unavailable or could not parse diagram",
            )
        if result.get("not_a_diagram"):
            raise HTTPException(status_code=422, detail="The agent found no diagram in this region")
        if result.get("topology_unverified"):
            raise HTTPException(status_code=422, detail="The agent could not verify the diagram connections against the scan")
        model_data = result.get("model") if isinstance(result.get("model"), dict) else None
        if model_data is None:
            raise HTTPException(status_code=503, detail="Vision agent returned invalid diagram model")
        kg = (graphs_store.get(job_id) or {}).get("kg")
        apply_diagram_reconstruction(node, dict(result, target_lang=body.target_lang), kg=kg)
        if job_id in job_manager._jobs:
            _persist_doc(job_id, doc)
        audit_logger.log(
            "DIAGRAM_RECONSTRUCTED",
            "agent",
            {
                "job_id": job_id,
                "block_id": block_id,
                "model": result.get("agent_model", ""),
                "nodes": len(model_data.get("nodes") or []),
                "edges": len(model_data.get("edges") or []),
            },
        )
        return {"status": "reconstructed", "block_id": block_id, **result}

    async def _do_reconstruct_all(
        job_id: str,
        target_lang: str,
        force: bool,
        ctx: Any = None,
        page_indices: Optional[List[int]] = None,
        preserve_geometry: bool = False,
    ) -> Dict[str, Any]:
        from src.assembler.diagram_reconstructor import (
            apply_diagram_label_localization,
            apply_diagram_reconstruction,
            has_diagram_translation,
            reconstruct_diagram,
        )
        from src.assembler.diagram_labels import localize_diagram_labels

        doc = _settled_doc(job_id)
        diagrams = _collect_diagrams(doc)
        if page_indices is not None:
            pages = set(page_indices)
            diagrams = [n for n in diagrams if n.visual_layout and n.visual_layout.page_or_screen_index in pages]
        kg = (graphs_store.get(job_id) or {}).get("kg")
        reconstructed = failed = skipped = not_diagrams = 0
        localized = labels_translated = 0
        unsaved = 0
        total = len(diagrams)
        for idx, node in enumerate(diagrams, 1):
            if ctx is not None:
                if await ctx.is_cancelled():
                    break
                await ctx.set_progress(idx / total, message=f"Реконструкция схем: {idx}/{total}")
            vl = getattr(node, "visual_layout", None)
            metadata = node.metadata or {}
            already_localized = target_lang in (metadata.get("diagram_label_localizations") or {})
            if preserve_geometry and (metadata.get("diagram_verified") or (already_localized and not force)):
                skipped += 1
                continue
            if not preserve_geometry and not force and (
                has_diagram_translation(node, target_lang) or metadata.get("diagram_not_a_diagram")
            ):
                skipped += 1
                continue
            bb = getattr(vl, "bounding_box", None) if vl else None
            if bb is not None and not preserve_geometry:
                bw = float(bb.x1) - float(bb.x0)
                bh = float(bb.y1) - float(bb.y0)
                if bw < 0.12 or bh < 0.08 or (bw * bh) < 0.015:
                    skipped += 1
                    continue
            try:
                png = await _render_diagram_crop_png(job_id, doc, node)
                if preserve_geometry:
                    result = await asyncio.to_thread(localize_diagram_labels, node, png, target_lang)
                    if result is None:
                        failed += 1
                        continue
                    apply_diagram_label_localization(node, target_lang, result)
                    localized += int(bool(result["labels"]))
                    labels_translated += len(result["labels"])
                    unsaved += 1
                    if unsaved >= 12:
                        _persist_doc(job_id, doc)
                        unsaved = 0
                    continue
                labels = [
                    str(lbl.get("text") or "").strip()
                    for lbl in (getattr(node, "labels", None) or [])
                    if isinstance(lbl, dict) and str(lbl.get("text") or "").strip()
                ]
                caption = getattr(node, "caption_text", "") or getattr(node, "alt_text", "") or ""
                result = await asyncio.to_thread(
                    reconstruct_diagram,
                    png,
                    labels=labels,
                    caption=caption,
                    target_lang=target_lang,
                    force=force,
                )
                if result is None:
                    failed += 1
                elif result.get("not_a_diagram"):
                    not_diagrams += 1
                    if not metadata.get("diagram_model"):
                        node.metadata = dict(metadata, diagram_not_a_diagram=True)
                        unsaved += 1
                else:
                    apply_diagram_reconstruction(node, dict(result, target_lang=target_lang), kg=kg)
                    reconstructed += 1
                    unsaved += 1
                if unsaved >= 12:
                    _persist_doc(job_id, doc)
                    unsaved = 0
            except Exception:
                failed += 1
                logging.getLogger(__name__).exception(
                    "Failed to reconstruct diagram %s for job %s", node.id, job_id
                )
        if unsaved:
            _persist_doc(job_id, doc)
        return {
            "status": "completed",
            "total": total,
            "reconstructed": reconstructed,
            "failed": failed,
            "skipped": skipped,
            "not_diagrams": not_diagrams,
            "localized": localized,
            "labels_translated": labels_translated,
        }

    @app.post("/api/v1/jobs/{job_id}/diagrams/reconstruct-all")
    async def reconstruct_all_diagrams(
        job_id: str,
        body: DiagramReconstructRequest = DiagramReconstructRequest(),
    ) -> Dict[str, Any]:
        """Reconstruct every DiagramBlock in a job into structured schematics + Mermaid + TikZ."""
        if body.async_mode:
            _settled_doc(job_id)
            task_id = await pyjobkit_bridge.submit_kae_job(
                job_type="reconstruct_diagrams",
                payload={
                    "job_id": job_id,
                    "target_lang": body.target_lang,
                    "force": body.force,
                    "page_indices": body.page_indices,
                    "preserve_geometry": body.preserve_geometry,
                },
                priority=40,
                max_attempts=2,
                timeout_s=3600,
                tags=[f"doc:{job_id}", "reconstruct_diagrams"],
            )
            return {"status": "queued", "job_id": job_id, "task_id": task_id}
        return await _do_reconstruct_all(job_id, body.target_lang, body.force, page_indices=body.page_indices,
                                         preserve_geometry=body.preserve_geometry)

    async def _render_block_png(job_id: str, doc: KnowledgeDocument, node: Any) -> bytes:
        """Render a block's source page region to PNG bytes (for /infer agents)."""
        vl = getattr(node, "visual_layout", None)
        if vl is None or vl.bounding_box is None:
            raise HTTPException(400, "Block has no region")
        import pymupdf as fitz
        pdf_doc = await _open_source_pdf(job_id, doc)
        pg = vl.page_or_screen_index
        if pg < 0 or pg >= len(pdf_doc):
            pdf_doc.close()
            raise HTTPException(400, "Block page out of range")

        def _render() -> bytes:
            try:
                page = pdf_doc[pg]
                pw, ph = page.rect.width, page.rect.height
                bb = vl.bounding_box
                clip = fitz.Rect(bb.x0 * pw, bb.y0 * ph, bb.x1 * pw, bb.y1 * ph) & page.rect
                if clip.is_empty or clip.width <= 0 or clip.height <= 0:
                    raise HTTPException(400, "Block region is empty")
                return page.get_pixmap(clip=clip, dpi=100).tobytes("png")
            finally:
                pdf_doc.close()

        return await asyncio.to_thread(_render)

    def _validate_agent_host(host: str) -> str:
        import ipaddress
        import socket
        from urllib.parse import urlparse

        parsed = urlparse((host or "").strip())
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            raise HTTPException(400, "Agent host must be a valid http:// or https:// URL")
        if parsed.username is not None or parsed.password is not None:
            raise HTTPException(400, "Userinfo in agent host URL is not allowed")
        if parsed.port is not None and not (1 <= parsed.port <= 65535):
            raise HTTPException(400, "Invalid port in agent host URL")
        hostname = parsed.hostname
        ip = None
        try:
            ip = ipaddress.ip_address(hostname)
        except ValueError:
            try:
                ip = ipaddress.IPv4Address(socket.inet_aton(hostname))
            except OSError:
                ip = None
        _cgnat = ipaddress.ip_network("100.64.0.0/10")
        _this_net = ipaddress.ip_network("0.0.0.0/8")

        def _bad_ip(addr: Any) -> bool:
            check = (
                addr.ipv4_mapped
                if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped is not None
                else addr
            )
            return (
                check.is_link_local
                or check.is_multicast
                or check.is_unspecified
                or check.is_reserved
                or (isinstance(check, ipaddress.IPv4Address) and (check in _cgnat or check in _this_net))
            )

        if ip is not None:
            if _bad_ip(ip):
                raise HTTPException(400, f"Agent host address is not allowed: {hostname}")
        else:
            try:
                infos = socket.getaddrinfo(
                    hostname,
                    parsed.port or (443 if parsed.scheme == "https" else 80),
                    type=socket.SOCK_STREAM,
                )
            except OSError:
                infos = []
            for info in infos:
                try:
                    resolved = ipaddress.ip_address(str(info[4][0]))
                except ValueError:
                    continue
                if _bad_ip(resolved):
                    raise HTTPException(400, f"Agent host resolves to disallowed address: {hostname}")
        return host.strip().rstrip("/")

    def _no_redirect_open(req: Any, timeout: float):
        import urllib.request

        class _NoRedirect(urllib.request.HTTPRedirectHandler):
            def redirect_request(self, req, fp, code, msg, headers, newurl):
                return None

        return urllib.request.build_opener(_NoRedirect).open(req, timeout=timeout)

    def _read_limited(resp: Any, limit: int) -> Optional[bytes]:
        try:
            raw = resp.read(limit + 1)
        except TypeError:
            raw = resp.read()
        if len(raw) > limit:
            return None
        return raw

    def _call_infer(host: str, task: str, image_b64: str) -> Optional[str]:
        """POST an image region to a multimodel/got-ocr agent → recognized text."""
        import urllib.request
        safe_host = _validate_agent_host(host)
        endpoint = "/infer"
        body = json.dumps({"image_b64": image_b64, "task": task}).encode()
        try:
            req = urllib.request.Request(f"{safe_host}{endpoint}", data=body,
                                         headers={"Content-Type": "application/json"})
            with _no_redirect_open(req, timeout=180) as r:
                raw = _read_limited(r, 16 * 1024 * 1024)
                if raw is None:
                    return None
                return json.loads(raw).get("text", "")
        except Exception:
            # Backwards-compat: old GOT-OCR agents expose /ocr instead of /infer.
            try:
                req = urllib.request.Request(f"{safe_host}/ocr", data=body,
                                             headers={"Content-Type": "application/json"})
                with _no_redirect_open(req, timeout=180) as r:
                    raw = _read_limited(r, 16 * 1024 * 1024)
                    if raw is None:
                        return None
                    return json.loads(raw).get("text", "")
            except Exception:
                logging.getLogger(__name__).exception("infer call failed")
                return None

    @app.post("/api/v1/jobs/{job_id}/table/{block_id}/recognize")
    async def recognize_table(job_id: str, block_id: str) -> Dict[str, Any]:
        """Send a table region to the `table`-role agent (GOT-OCR/MinerU) and store
        the returned LaTeX on the TableBlock (used as-is at book assembly)."""
        import base64
        doc = _settled_doc(job_id)
        node = _find_node(doc, block_id)
        if node is None or not isinstance(node, TableBlock):
            raise HTTPException(404, "Table not found")
        host, model, kind = await asyncio.to_thread(_pick_agent_for_role, "table")
        if not host:
            raise HTTPException(503, "No agent with role 'table' available")
        png = await _render_block_png(job_id, doc, node)
        if kind in ("openai", "ollama"):
            from src.agents.router import call_infer as router_call_infer
            table_prompt = (
                "Transcribe this table image into valid LaTeX tabular code. "
                "Output ONLY the LaTeX tabular block, nothing else."
            )
            latex = await asyncio.to_thread(
                router_call_infer,
                host,
                "table",
                png,
                prompt=table_prompt,
                kind=kind,
                model=model,
                timeout=180,
                attempts=1,
            )
        else:
            latex = await asyncio.to_thread(_call_infer, host, "table", base64.b64encode(png).decode())
        if not latex:
            raise HTTPException(503, "Table agent failed")
        if not node.metadata:
            node.metadata = {}
        node.metadata["latex"] = latex.strip()
        node.classification_confidence = 0.95
        node.update_confidence()
        _persist_doc(job_id, doc)
        audit_logger.log("TABLE_RECOGNIZED", "agent", {"job_id": job_id, "block_id": block_id})
        return {"status": "recognized", "block_id": block_id, "latex": latex.strip()}

    class TechnicalRecognitionRequest(BaseModel):
        page_index: int = Field(ge=0)
        bbox: tuple[float, float, float, float]
        kind: Literal["table", "z80_listing"]
        target_lang: str = Field(default="", max_length=64)

    @app.post("/api/v1/jobs/{job_id}/technical-recognition")
    async def technical_recognition(job_id: str, body: TechnicalRecognitionRequest) -> Dict[str, Any]:
        """Read a source region twice and persist it as KRM when its values agree."""
        import pymupdf as fitz

        from src.assembler.source_review import replace_reviewed_region
        from src.assembler.technical_recognition import (
            RecognitionUnavailable,
            UnverifiedRecognition,
            recognize_technical_region,
        )

        try:
            region = NormalizedRect(*body.bbox)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        if not region.width or not region.height:
            raise HTTPException(422, "Empty source region")
        doc = _settled_doc(job_id)
        pdf = await _open_source_pdf(job_id, doc)

        def render() -> bytes:
            with pdf:
                if body.page_index >= len(pdf):
                    raise HTTPException(422, "Source page out of range")
                page = pdf[body.page_index]
                w, h = page.rect.width, page.rect.height
                clip = fitz.Rect(w * region.x0, h * region.y0, w * region.x1, h * region.y1) & page.rect
                if clip.is_empty or clip.width <= 0 or clip.height <= 0:
                    raise HTTPException(422, "Empty source region")
                zoom = min(4.0, 2200 / max(clip.width, clip.height))
                return page.get_pixmap(clip=clip, matrix=fitz.Matrix(zoom, zoom), colorspace=fitz.csGRAY).tobytes("png")

        try:
            png = await asyncio.to_thread(render)
            replacement = await asyncio.to_thread(recognize_technical_region, png, body.kind, body.target_lang)
        except UnverifiedRecognition as exc:
            raise HTTPException(422, str(exc)) from exc
        except RecognitionUnavailable as exc:
            raise HTTPException(503, str(exc)) from exc
        if _settled_doc(job_id) is not doc:
            raise HTTPException(409, "Document changed during recognition")
        try:
            replace_reviewed_region(
                doc, body.page_index, region, replacement, replace_source_scan=True,
                persist=lambda: _persist_doc(job_id, doc),
            )
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc
        verification = replacement.metadata["technical_recognition"]
        audit_logger.log("TECHNICAL_REGION_RECOGNIZED", "agent", {
            "job_id": job_id, "block_id": replacement.id, "page_index": body.page_index, **verification,
        })
        return {"status": "verified", "block_id": replacement.id, **verification}

    # --- SemanticChunker & Translation Endpoints ---

    @app.delete("/api/v1/jobs/{job_id}")
    async def delete_job(job_id: str) -> Dict[str, Any]:
        safe_job_id = os.path.basename(job_id)
        if not safe_job_id or safe_job_id in (".", "..") or safe_job_id != job_id:
            raise HTTPException(status_code=404, detail="Job not found")
        ssd_dir = _job_dir(safe_job_id)
        interrupted_imports.discard(safe_job_id)
        stop = translation_runs.get(safe_job_id)
        if stop is not None:
            stop.set()
        try:
            pending = await pyjobkit_bridge.pending_jobs(
                "import_upload", "import_sep", "translate", "reconstruct_diagrams", "assemble"
            )
            for task in pending:
                task_payload = task.get("payload") or {}
                if isinstance(task_payload, dict) and task_payload.get("job_id") == safe_job_id:
                    await pyjobkit_bridge.cancel_job(str(task["id"]))
        except Exception:
            logging.getLogger(__name__).warning("Failed to cancel PyJobKit tasks for deleted job %s", safe_job_id)
        json_path = os.path.join(_docs_dir, f"{safe_job_id}.json")
        try:
            os.remove(json_path)
        except FileNotFoundError:
            pass
        docs_store.pop(safe_job_id, None)
        graphs_store.pop(safe_job_id, None)
        progress_store.pop(safe_job_id, None)
        job_manager._jobs.pop(safe_job_id, None)
        if os.path.isdir(ssd_dir):
            import shutil
            await asyncio.to_thread(shutil.rmtree, ssd_dir, True)
        return {"status": "deleted", "job_id": safe_job_id}

    def _build_job_chunks(job_id: str, doc: KnowledgeDocument):
        graphs = graphs_store.get(job_id, {})
        return SemanticChunker().build_chunks(doc, graphs.get("rg", ReadingGraph()), graphs.get("kg", KnowledgeGraph()))

    @app.get("/api/v1/jobs/{job_id}/chunks")
    async def get_job_chunks(job_id: str) -> Dict[str, Any]:
        return AIKnowledgeExporter.export_chunks_manifest(_build_job_chunks(job_id, _settled_doc(job_id)))

    @app.get("/api/v1/jobs/{job_id}/dataset")
    async def get_job_dataset(job_id: str, kind: str = "instruction") -> Dict[str, Any]:
        """Legacy chunk-copy export (RFC 0018 §3). Reviewed SFT uses /api/v1/sft/datasets."""
        if kind not in ("instruction", "qa"):
            raise HTTPException(status_code=400, detail="kind must be 'instruction' or 'qa'")

        chunks = _build_job_chunks(job_id, _settled_doc(job_id))
        items = (
            DatasetGenerator.generate_instruction_dataset(chunks)
            if kind == "instruction"
            else DatasetGenerator.generate_qa_dataset(chunks)
        )
        return {"job_id": job_id, "kind": kind, "mode": "legacy_chunk_copy", "count": len(items), "items": items}

    class RetrievalEvalRequest(BaseModel):
        retrieved_ids: List[str]
        relevant_ids: Union[List[str], Dict[str, float]]
        k: int = 10

    @app.post("/api/v1/eval/retrieval")
    async def evaluate_retrieval(body: RetrievalEvalRequest) -> Dict[str, Any]:
        """Recall@K / MRR / nDCG@K for one query (RFC 0018 §2)."""
        relevant_for_rank = (
            list(body.relevant_ids)
            if isinstance(body.relevant_ids, dict)
            else body.relevant_ids
        )
        try:
            ndcg = RetrievalEvaluator.compute_ndcg(
                body.retrieved_ids, body.relevant_ids, body.k
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return {
            "recall_at_k": RetrievalEvaluator.compute_recall_at_k(
                body.retrieved_ids, relevant_for_rank, body.k
            ),
            "mrr_score": RetrievalEvaluator.compute_mrr(
                body.retrieved_ids, relevant_for_rank
            ),
            "ndcg_score": ndcg,
            "k": body.k,
        }

    # Running whole-document translations: job id → the event that stops one.
    translation_runs: Dict[str, threading.Event] = {}
    assembly_runs: set[str] = set()
    translation_workers: set[str] = set()

    class TranslateRequest(BaseModel):
        source_text: str
        target_lang: str = "Russian"
        page_number: Optional[int] = None

    @app.post("/api/v1/jobs/{job_id}/translate")
    async def translate_page(job_id: str, body: TranslateRequest) -> Dict[str, Any]:
        doc = _settled_doc(job_id)
        from src.assembler.translator import _build_translate_prompt, _call_target, translation_targets
        prompt = _build_translate_prompt(body.source_text, body.target_lang)

        # The agents and the prompt of the whole-document job. Probing and the
        # LLM call block for seconds to minutes: off the event loop.
        def _translate_sync() -> Optional[str]:
            targets = translation_targets()
            return _call_target(targets[0], prompt) if targets else None

        translated = await asyncio.to_thread(_translate_sync)
        if not translated:
            raise HTTPException(status_code=503, detail="LLM unavailable or timed out")
        audit_logger.log("TRANSLATION_REQUESTED", "api", {
            "job_id": job_id, "page_number": body.page_number,
            "target_lang": body.target_lang,
        })
        return {"translated_text": translated.strip(), "page_number": body.page_number}

    class AssembleRequest(BaseModel):
        target_lang: str = "Russian"
        page_aware: bool = True
        async_mode: bool = False

        @field_validator("target_lang")
        @classmethod
        def _one_file_name(cls, lang: str) -> str:
            # The language names the output file; "x/../../elsewhere" wrote
            # the book outside the job's directory.
            if (
                not lang
                or len(lang) > 64
                or lang.strip() != lang
                or lang.startswith(".")
                or lang.endswith(".")
                or ".." in lang
                or "/" in lang
                or "\\" in lang
                or any(ord(c) < 32 for c in lang)
            ):
                raise ValueError("target_lang must be a language name, without path separators")
            return lang

    class PreviewRequest(BaseModel):
        target_lang: str = ""

        @field_validator("target_lang")
        @classmethod
        def _safe_preview_lang(cls, lang: str) -> str:
            if not lang:
                return lang
            if (
                len(lang) > 64
                or lang.strip() != lang
                or ".." in lang
                or "/" in lang
                or "\\" in lang
                or any(ord(c) < 32 for c in lang)
            ):
                raise ValueError("target_lang must be a language name, without path separators")
            return lang

    @app.post("/api/v1/jobs/{job_id}/assemble/preview")
    async def assemble_preview(job_id: str, body: PreviewRequest = PreviewRequest()) -> Dict[str, Any]:
        """Assemble document from KRM (page-aware layout).

        Pass target_lang (e.g. "Russian") to render translations;
        omit it for a source-language preview.
        """
        doc = _settled_doc(job_id)
        from src.assembler.translator import _generate_pdf
        lang = body.target_lang or _infer_target_lang(job_id)
        output_path = os.path.join(_job_dir(job_id), "preview_pages.pdf")
        os.makedirs(os.path.dirname(output_path), exist_ok=True)

        def _run():
            return _generate_pdf(doc, lang, output_path, job_id, page_aware=True)

        await asyncio.to_thread(_run)
        audit_logger.log("BOOK_ASSEMBLED", "api", {
            "job_id": job_id, "target_lang": lang, "mode": "preview",
            "output": output_path,
        })
        return {"status": "completed", "download_url": f"/api/v1/jobs/{job_id}/download/preview"}

    @app.get("/api/v1/jobs/{job_id}/download/preview")
    async def download_preview(job_id: str):
        path = os.path.join(_job_dir(job_id), "preview_pages.pdf")
        if not os.path.exists(path):
            raise HTTPException(status_code=404, detail="No preview PDF found")
        return FileResponse(path, filename=os.path.basename(path),
                            media_type="application/pdf")

    async def _do_assemble_book(job_id: str, target_lang: str, ctx: Any = None) -> Dict[str, Any]:
        doc = _settled_doc(job_id)
        if job_id in translation_runs:
            raise HTTPException(status_code=409, detail="Translation is still running")
        if job_id in assembly_runs:
            raise HTTPException(status_code=409, detail="Assembly is already running")
        if (
            not target_lang
            or len(target_lang) > 64
            or target_lang.strip() != target_lang
            or target_lang.startswith(".")
            or target_lang.endswith(".")
            or "/" in target_lang
            or "\\" in target_lang
            or ".." in target_lang
            or any(ord(c) < 32 for c in target_lang)
        ):
            raise HTTPException(status_code=400, detail="Invalid target_lang")
        from src.assembler.translator import assemble_book
        job_dir = os.path.realpath(_job_dir(job_id))
        output_path = os.path.join(_job_dir(job_id), f"translated_{target_lang.lower()}.pdf")
        if os.path.commonpath([job_dir, os.path.realpath(output_path)]) != job_dir:
            raise HTTPException(status_code=400, detail="Invalid target_lang")
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        assembly_runs.add(job_id)
        try:
            if ctx is not None:
                await ctx.set_progress(0.2, message="Сборка PDF (XeLaTeX)...")
            counts = await asyncio.to_thread(assemble_book, doc, target_lang, output_path, job_id)
            desynced = hitl_manager.flag_desynchronized_nodes(doc)
            if ctx is not None:
                await ctx.set_progress(1.0, message="PDF собран")
        finally:
            assembly_runs.discard(job_id)
        audit_logger.log("BOOK_ASSEMBLED", "api", {
            "job_id": job_id, "target_lang": target_lang, "output": output_path,
            "desynced_segments": len(desynced), **counts,
        })
        return {"status": "completed", "download_url": f"/api/v1/jobs/{job_id}/download/translated",
                **counts}

    @app.post("/api/v1/jobs/{job_id}/assemble")
    async def assemble_translated_book(job_id: str, body: AssembleRequest) -> Dict[str, Any]:
        """Render the translated book from the segments the translation job
        recorded (POST .../translate/start). Nothing is translated here: this
        used to translate the whole book again inside the request, under a
        one-hour budget, and whatever did not fit went out in English."""
        if body.async_mode:
            _settled_doc(job_id)
            if job_id in translation_runs:
                raise HTTPException(status_code=409, detail="Translation is still running")
            task_id = await pyjobkit_bridge.submit_kae_job(
                job_type="assemble",
                payload={"job_id": job_id, "target_lang": body.target_lang},
                priority=30,
                max_attempts=1,
                timeout_s=3600,
                tags=[f"doc:{job_id}", "assemble"],
            )
            return {"status": "queued", "job_id": job_id, "task_id": task_id}
        return await _do_assemble_book(job_id, body.target_lang)

    def _pick_agent() -> tuple:
        """First reachable agent + its active model, from the agent manager config."""
        for a in _load_agents_config():
            available, models = _probe_ollama(a["host"])
            if available:
                return a["host"], (a.get("active_model") or (models[0] if models else None))
        return None, None

    class TranslateAllRequest(BaseModel):
        target_lang: str = "Russian"

    # Seconds between saves of a running translation. A unit is an LLM call of
    # seconds to minutes and the document JSON is megabytes; a stop loses at
    # most this much work.
    TRANSLATION_SAVE_EVERY = 30.0

    @app.post("/api/v1/jobs/{job_id}/translate/start")
    async def translate_all_start(job_id: str, body: TranslateAllRequest) -> Dict[str, Any]:
        """
        Start — or resume — the background translation of the whole document
        (src/assembler/translator). Segments land on each block's metadata as
        they come, without mutating the source (RFC 0021 §5.1); the document is
        saved as the job goes, and starting again skips every unit already
        translated from the same text with the same prompt (§2.2).
        """
        doc = _settled_doc(job_id)
        if job_id in translation_runs:
            raise HTTPException(status_code=409, detail="Translation is already running")

        from src.assembler.translator import translation_completeness, translation_targets

        stop = threading.Event()
        translation_runs[job_id] = stop
        try:
            targets = await asyncio.to_thread(translation_targets)
            if stop.is_set():
                raise HTTPException(status_code=409, detail="Translation start cancelled")
            if not targets:
                raise HTTPException(status_code=503, detail="No reachable translation agent")
            audit = translation_completeness(doc, body.target_lang, require_current_prompt=True)
            total = audit["total"]
            cached = total - audit["missing"]
            progress_store[job_id] = {
                "step": cached,
                "total": total,
                "stage": f"Перевод: {cached}/{total}",
            }
            task_id = await pyjobkit_bridge.submit_kae_job(
                job_type="translate",
                payload={"job_id": job_id, "target_lang": body.target_lang},
                priority=50,
                max_attempts=1,
                timeout_s=28800,
                tags=[f"doc:{job_id}", "translate"],
            )
        except (Exception, asyncio.CancelledError):
            _clear_translation(job_id, stop)
            raise
        if translation_runs.get(job_id) is stop:
            translation_task_ids[job_id] = task_id
            if stop.is_set():
                await _cancel_translation(job_id, stop, task_id)
        return {
            "status": "started", "task_id": task_id, "total_units": total, "cached": cached,
            "total_pages": (doc.metadata or {}).get("page_count", 0),
            "agents": sorted({t.name for t in targets}),
            "agent": targets[0].host, "model": targets[0].model,
        }

    def _clear_translation(job_id: str, stop: threading.Event) -> None:
        if translation_runs.get(job_id) is stop:
            translation_runs.pop(job_id)
            translation_task_ids.pop(job_id, None)

    async def _cancel_translation(job_id: str, stop: threading.Event, task_id: Optional[str]) -> bool:
        stop.set()
        if task_id is None:
            return True  # The start request will observe stop before or after enqueue.
        cancelled = await pyjobkit_bridge.cancel_job(task_id)
        if task_id not in translation_workers and translation_runs.get(job_id) is stop:
            _clear_translation(job_id, stop)
            progress_store[job_id] = {**(progress_store.get(job_id) or {}), "stage": "stopped"}
        return cancelled

    @app.post("/api/v1/jobs/{job_id}/translate/stop")
    async def translate_all_stop(job_id: str) -> Dict[str, Any]:
        """Stop a running translation once the units in flight are back; what is
        done is saved, and starting again goes on from there."""
        stop = translation_runs.get(job_id)
        if stop is None:
            raise HTTPException(status_code=404, detail="No translation running")
        task_id = translation_task_ids.get(job_id)
        await _cancel_translation(job_id, stop, task_id)
        return {"status": "stopping", "task_id": task_id}

    @app.get("/api/v1/jobs/{job_id}/translate/audit")
    async def translate_audit(job_id: str, target_lang: str = "Russian") -> Dict[str, Any]:
        """Return translation completeness audit and any missed pages for `job_id`."""
        doc = _settled_doc(job_id)
        from src.assembler.translator import translation_completeness
        return translation_completeness(doc, target_lang)

    class TranslationReview(BaseModel):
        input_hash: str
        disposition: Literal["translation", "source", "scan"]
        target_text: str = ""

    class TranslationReviewRequest(BaseModel):
        target_lang: str = "Russian"
        reviews: Dict[str, TranslationReview]

    @app.get("/api/v1/jobs/{job_id}/translate/pending")
    async def translate_pending(job_id: str, target_lang: str = "Russian") -> Dict[str, Any]:
        from src.assembler.translator import pending_translation_reviews

        return {"units": pending_translation_reviews(_settled_doc(job_id), target_lang)}

    @app.post("/api/v1/jobs/{job_id}/translate/review")
    async def translate_review(job_id: str, body: TranslationReviewRequest) -> Dict[str, Any]:
        from copy import deepcopy

        from src.assembler.translator import apply_translation_reviews, translation_completeness

        doc = _settled_doc(job_id)
        if job_id in translation_runs:
            raise HTTPException(status_code=409, detail="Translation is still running")
        reviews = {node_id: review.model_dump() for node_id, review in body.reviews.items()}
        if reviews:
            updated = deepcopy(doc)
            try:
                apply_translation_reviews(updated, body.target_lang, reviews)
            except ValueError as exc:
                raise HTTPException(status_code=409, detail=str(exc)) from exc
            _persist_doc(job_id, updated)
            docs_store[job_id] = updated
            audit_logger.log("TRANSLATION_REVIEWED", "api", {
                "job_id": job_id, "target_lang": body.target_lang, "review_count": len(reviews),
            })
            doc = updated
        return translation_completeness(doc, body.target_lang)

    @app.get("/api/v1/jobs/{job_id}/download/translated")
    async def download_translated(job_id: str):
        import glob
        pattern = os.path.join(glob.escape(_job_dir(job_id)), "translated_*.pdf")
        files = glob.glob(pattern)
        if not files:
            raise HTTPException(status_code=404, detail="No translated PDF found")
        return FileResponse(files[0], filename=os.path.basename(files[0]), media_type="application/pdf")

    # --- Agent Configuration ---

    AGENTS_CONFIG_PATH = os.path.join(kae_ssd_path, "agents.json")

    def _load_agents_config() -> List[Dict[str, str]]:
        if os.path.exists(AGENTS_CONFIG_PATH):
            with open(AGENTS_CONFIG_PATH) as f:
                return json.load(f)
        from src.analyzers.llm_refinement import OLLAMA_URL, OLLAMA_MODEL
        # RPi5 + small fast model first (default translation agent); OrangePi 7B
        # is slower on CPU. Users can reorder/retarget via the agent manager.
        defaults = [
            {"name": "RPi5", "host": os.environ.get("LLM_AGENT_URL_2", "http://192.168.88.71:11434"),
             "active_model": "llama3.1:8b", "kind": "ollama", "roles": ["translate", "refine"]},
            {"name": "OrangePi", "host": OLLAMA_URL, "active_model": OLLAMA_MODEL,
             "kind": "ollama", "roles": []},
        ]
        _save_agents_config(defaults)
        return defaults

    _agents_config_lock = threading.RLock()

    def _save_agents_config(agents: List[Dict[str, str]]) -> None:
        from tempfile import NamedTemporaryFile
        parent = os.path.dirname(AGENTS_CONFIG_PATH) or "."
        with _agents_config_lock:
            os.makedirs(parent, exist_ok=True)
            with NamedTemporaryFile("w", encoding="utf-8", dir=parent, prefix=".agents-", suffix=".tmp", delete=False) as f:
                tmp_path = f.name
                try:
                    json.dump(agents, f, indent=2)
                    f.flush()
                    os.fsync(f.fileno())
                    os.replace(tmp_path, AGENTS_CONFIG_PATH)
                except BaseException:
                    if os.path.exists(tmp_path):
                        os.unlink(tmp_path)
                    raise

    def _probe_ollama(host: str) -> tuple:
        import urllib.request
        try:
            safe_host = _validate_agent_host(host)
            req = urllib.request.Request(f"{safe_host}/api/tags")
            with _no_redirect_open(req, timeout=3) as resp:
                raw = _read_limited(resp, 8 * 1024 * 1024)
                if raw is None:
                    return False, []
                data = json.loads(raw)
                return True, [m["name"] for m in data.get("models", [])]
        except Exception:
            return False, []

    def _probe_agent(host: str, kind: str, token: Optional[str] = None) -> tuple:
        """Health-check an agent.
        Returns (available, models, extra) where extra is any additional health
        payload (for kind=managed: {runner, runner_url, queue_depth}).
        """
        try:
            safe_host = _validate_agent_host(host)
        except HTTPException:
            return False, [], {}
        if kind == "openai":
            from src.agents.router import _probe_openai
            ok, models = _probe_openai(safe_host, token)
            return ok, models, {}
        if kind in ("got-ocr", "multimodel", "managed"):
            import urllib.request
            try:
                req = urllib.request.Request(f"{safe_host}/health")
                with _no_redirect_open(req, timeout=5) as resp:
                    raw = _read_limited(resp, 8 * 1024 * 1024)
                    if raw is None:
                        return False, [], {}
                    data = json.loads(raw)
                    tasks = data.get("tasks") or [data.get("model", kind)]
                    extra = {}
                    if kind == "managed":
                        # Surface RFC 0022 §4.1 fields for UI (Stage 6).
                        extra = {
                            "runner": data.get("runner"),
                            "runner_url": data.get("runner_url"),
                            "queue_depth": data.get("queue_depth"),
                        }
                    return True, tasks, extra
            except Exception:
                return False, [], {}
        ok, models = _probe_ollama(host)
        return ok, models, {}

    # --- Skills API (RFC 0006) ---

    _skills_runner_instance: Optional[Any] = None

    def _get_skills_runner() -> Any:
        nonlocal _skills_runner_instance
        if _skills_runner_instance is None:
            from src.skills.runner import SkillsRunner
            from pathlib import Path
            runner = SkillsRunner()
            skills_dir = Path("skills")
            if skills_dir.exists():
                runner.load_directory(skills_dir)
            _skills_runner_instance = runner
        return _skills_runner_instance

    @app.get("/api/v1/skills")
    async def list_skills() -> List[Dict[str, Any]]:
        runner = _get_skills_runner()
        result = []
        for name, pack in runner.packs.items():
            result.append({
                "name": pack.name,
                "version": pack.version,
                "description": pack.metadata.get("description", ""),
                "apply_when": pack.apply_when,
                "steps": pack.steps,
                "disabled": pack.disabled,
            })
        return result

    @app.post("/api/v1/skills/{skill_name}/activate")
    async def activate_skill(skill_name: str, job_id: str) -> Dict[str, Any]:
        runner = _get_skills_runner()
        pack = runner.packs.get(skill_name)
        if pack is None:
            raise HTTPException(status_code=404, detail=f"Skill pack '{skill_name}' not found")
        doc = _settled_doc(job_id)
        active = doc.metadata.setdefault("active_skills", [])
        if skill_name not in active:
            active.append(skill_name)
        _persist_doc(job_id, doc)
        return {
            "status": "activated",
            "skill": skill_name,
            "job_id": job_id,
            "pipeline_steps": len(runner.build_pipeline(pack)),
        }

    @app.get("/api/v1/agents/config")
    async def get_agents_config() -> Dict[str, Any]:
        from src.agents.router import _token_for_agent, agent_credential_bindings, agent_credential_id

        saved = _load_agents_config()
        bindings = agent_credential_bindings()
        result = []
        for h in saved:
            kind = h.get("kind", "ollama")
            available, models, extra = _probe_agent(h["host"], kind, _token_for_agent(h))
            active = h.get("active_model", "")
            if available and active and models and active not in models:
                active = models[0] if models else ""
            entry = {
                "name": h["name"],
                "host": h["host"],
                "kind": kind,
                "roles": h.get("roles", []),
                "credential_id": agent_credential_id(h, bindings),
                "models": models,
                "active_model": active,
                "available": available,
            }
            entry.update({k: v for k, v in extra.items() if v is not None})
            result.append(entry)
        return {"agents": result}

    class AgentCreateRequest(BaseModel):
        name: str
        host: str
        active_model: str = ""
        kind: str = "ollama"
        roles: List[str] = Field(default_factory=list)
        credential_id: Optional[str] = None
        # Reject obsolete client input explicitly. Environment names belong to
        # operator configuration, where they can be bound to a specific host.
        api_key_env: Optional[str] = None

    def _validate_agent_credential(body: AgentCreateRequest) -> None:
        from src.agents.router import agent_credential_bindings, agent_credential_id

        if body.api_key_env is not None:
            raise HTTPException(422, "Use a server-configured credential_id")
        if body.credential_id and not agent_credential_id(
            body.model_dump(), agent_credential_bindings()
        ):
            raise HTTPException(422, "Credential is not configured for this agent endpoint")

    @app.post("/api/v1/agents/config")
    async def add_agent(body: AgentCreateRequest) -> Dict[str, Any]:
        safe_host = _validate_agent_host(body.host)
        _validate_agent_credential(body)
        with _agents_config_lock:
            agents = _load_agents_config()
            if any(a["host"] == safe_host for a in agents):
                raise HTTPException(400, "Agent with this host already exists")
            entry: Dict[str, Any] = {
                "name": body.name,
                "host": safe_host,
                "active_model": body.active_model,
                "kind": body.kind,
                "roles": body.roles,
            }
            if body.credential_id:
                entry["credential_id"] = body.credential_id
            agents.append(entry)
            _save_agents_config(agents)
        return {"status": "added", "name": body.name}

    @app.put("/api/v1/agents/config")
    async def update_agent(body: AgentCreateRequest) -> Dict[str, Any]:
        safe_host = _validate_agent_host(body.host)
        _validate_agent_credential(body)
        with _agents_config_lock:
            agents = _load_agents_config()
            for a in agents:
                if a["host"] == safe_host:
                    a["name"] = body.name
                    a["active_model"] = body.active_model
                    a["kind"] = body.kind
                    a["roles"] = body.roles
                    if body.credential_id is not None:
                        a["credential_id"] = body.credential_id
                        a.pop("api_key_env", None)
                    _save_agents_config(agents)
                    return {"status": "updated", "name": body.name}
        raise HTTPException(404, "Agent not found")

    def _pick_agent_for_role(role: str) -> tuple:
        """First reachable agent that declares `role`, else any reachable ollama for text roles.
        Returns (host, model, kind)."""
        from src.agents.router import _VISION_ROLES, _token_for_agent

        cfg = _load_agents_config()
        for a in cfg:
            if role in (a.get("roles") or []):
                kind = a.get("kind", "ollama")
                available, models, extra = _probe_agent(a["host"], kind, _token_for_agent(a))
                # For managed: only route when the underlying Runner is UP.
                if available and (kind != "managed" or extra.get("runner") == "up"):
                    model = a.get("active_model") or (models[0] if models else None)
                    return a["host"], model, kind
        if role in _VISION_ROLES:
            return None, None, ""
        # Fallback: any reachable ollama agent (keeps old behaviour working).
        for a in cfg:
            if a.get("kind", "ollama") == "ollama":
                available, models = _probe_ollama(a["host"])
                if available:
                    return a["host"], (a.get("active_model") or (models[0] if models else None)), "ollama"
        return None, None, "ollama"

    @app.delete("/api/v1/agents/{host:path}")
    async def delete_agent(host: str) -> Dict[str, Any]:
        with _agents_config_lock:
            agents = _load_agents_config()
            new = [a for a in agents if a["host"] != host]
            if len(new) == len(agents):
                raise HTTPException(404, "Agent not found")
            _save_agents_config(new)
        return {"status": "deleted"}

    # --- Node Refinement (HITL / LLM Agent) ---

    class RefineRequest(BaseModel):
        node_id: str
        mode: str  # 'agent' | 'manual'
        patch: Optional[Dict[str, Any]] = None

    @app.post("/api/v1/jobs/{job_id}/refine")
    async def refine_node(job_id: str, body: RefineRequest) -> Dict[str, Any]:
        doc = _settled_doc(job_id)

        def find_node(containers, node_id):
            for c in containers:
                if getattr(c, 'id', None) == node_id:
                    return c
                for child in getattr(c, 'children', []):
                    if getattr(child, 'id', None) == node_id:
                        return child
                found = find_node(getattr(c, 'children', []), node_id)
                if found:
                    return found
            return None

        target = find_node(doc.root_containers, body.node_id)
        if target is None:
            raise HTTPException(status_code=404, detail="Node not found")

        if body.mode == 'manual' and body.patch:
            if 'type' in body.patch and hasattr(target, 'block_type'):
                target.block_type = body.patch['type']
            if 'text' in body.patch and isinstance(body.patch['text'], str):
                if hasattr(target, 'title'):
                    target.title = body.patch['text']
            target.classification_confidence = 1.0
            target.extraction_confidence = 1.0
            if hasattr(target, 'update_confidence'):
                target.update_confidence()
            else:
                target.confidence_score = 1.0
            _persist_doc(job_id, doc)
            audit_logger.log("HITL_CORRECTION", "user", {
                "job_id": job_id, "node_id": body.node_id, "mode": "manual",
            })
            return {"status": "updated", "node_id": body.node_id}

        if body.mode == 'agent':
            from src.analyzers.llm_refinement import VALID_TYPES, OLLAMA_MODEL
            from src.analyzers.llm_refinement.rules import _call_ollama
            import re as _re
            text_parts = []
            if hasattr(target, 'inlines'):
                for inline in (target.inlines or []):
                    for span in getattr(inline, 'spans', []):
                        if hasattr(span, 'text'):
                            text_parts.append(span.text)
            elif hasattr(target, 'title'):
                text_parts.append(target.title or '')
            node_text = " ".join(text_parts).strip()
            if not node_text:
                return {"status": "error", "detail": "Node has no text"}

            snippet = node_text[:200]
            prompt = (
                f'Classify this text block from a book. Reply with ONLY one word from: '
                f'paragraph, toc_entry, caption, heading, code, formula, list_item, table_cell.\n\n'
                f'Text: "{snippet}"\n\nType:'
            )
            response = await asyncio.to_thread(_call_ollama, prompt)
            if not response:
                return {"status": "error", "detail": "LLM unavailable or timed out"}

            block_type = response.strip().lower().replace('"', '').replace("'", "").split()[0] if response.strip() else ""
            block_type = block_type.rstrip(".,;:")
            if block_type not in VALID_TYPES:
                for vt in VALID_TYPES:
                    if vt in response.lower():
                        block_type = vt
                        break

            if block_type in VALID_TYPES:
                target.classification_confidence = 0.85
                target.update_confidence()
                if not target.metadata:
                    target.metadata = {}
                target.metadata["llm_suggested_type"] = block_type
                target.metadata["llm_model"] = OLLAMA_MODEL
                _persist_doc(job_id, doc)

            audit_logger.log("HITL_CORRECTION", "llm_agent", {
                "job_id": job_id, "node_id": body.node_id, "mode": "agent",
                "llm_type": block_type, "raw": response.strip()[:100],
            })
            return {
                "status": "refined",
                "node_id": body.node_id,
                "llm_result": {"type": block_type, "confidence": target.confidence_score},
                "confidence": target.confidence_score,
            }

        raise HTTPException(status_code=400, detail=f"Unknown mode: {body.mode}")

    @app.post("/api/v1/jobs/{job_id}/refine-page/{page}")
    async def refine_page(job_id: str, page: int) -> Dict[str, Any]:
        """
        Page-level agent refinement: the agent looks at every block on one page at
        once (with its text and page image) and classifies the undetermined ones.
        More context than per-block refine, so it fixes what single blocks miss.
        """
        doc = _settled_doc(job_id)
        from src.analyzers.llm_refinement import VALID_TYPES
        from src.analyzers.llm_refinement.rules import _call_ollama

        def _text(n: Any) -> str:
            if hasattr(n, "inlines"):
                return " ".join(s.text for i in (n.inlines or [])
                                for s in getattr(i, "spans", []) if hasattr(s, "text")).strip()
            return (getattr(n, "title", "") or "").strip()

        # Collect non-tombstoned leaf blocks on this page.
        blocks: List[Any] = []
        def walk(nodes: list) -> None:  # type: ignore[type-arg]
            for n in nodes:
                if getattr(n, "is_tombstoned", False):
                    continue
                vl = getattr(n, "visual_layout", None)
                pg = getattr(vl, "page_or_screen_index", None) if vl else None
                if pg == page and not isinstance(n, ContainerUnit) and _text(n):
                    blocks.append(n)
                if getattr(n, "children", None):
                    walk(n.children)
        for c in doc.root_containers:
            walk([c])

        if not blocks:
            return {"status": "empty", "page": page, "refined": 0}

        listing = "\n".join(f'{i+1}. "{_text(b)[:120]}"' for i, b in enumerate(blocks))
        prompt = (
            "This image is one page of a scanned book. Along with it you get the "
            "text blocks extracted from the page, in reading order.\n\n"
            f"BLOCKS:\n{listing}\n\n"
            "First decide the PAGE ROLE: title, toc, table, diagram, figure, code, "
            "formula, text. Then classify EACH block: paragraph, heading, toc_entry, "
            "caption, code, formula, list_item, table_cell, title, label.\n"
            'Reply with ONLY JSON: {"role":"...","blocks":[{"n":1,"type":"..."},...]}. '
            "No prose, no code fences."
        )

        # Prefer a vision agent (sees the page image); fall back to text-only ollama.
        from src.agents.router import pick as _pick_role, call_infer as _call_agent
        from src.analyzers.source_io import resolve_source_path as _resolve_source_path
        host_v, model_v, kind_v = _pick_role("vision")
        model = model_v
        resp: Optional[str] = None
        if host_v:
            try:
                import pymupdf as fitz
                pdf = await _open_source_pdf(job_id, doc)
                def _render_refine_page() -> Optional[bytes]:
                    try:
                        if 0 <= page < len(pdf):
                            return pdf[page].get_pixmap(dpi=100).tobytes("png")
                        return None
                    finally:
                        pdf.close()
                png = await asyncio.to_thread(_render_refine_page)
                if png is not None:
                    resp = await asyncio.to_thread(
                        _call_agent, host_v, "vision", png, prompt,
                        kind=kind_v, model=model_v,
                    )
            except Exception:
                logging.getLogger(__name__).exception("vision refine-page failed; falling back")
        if not resp:
            host, model = _pick_agent()
            resp = await asyncio.to_thread(_call_ollama, prompt, host=host, model=model)
        if not resp:
            raise HTTPException(status_code=503, detail="Agent unavailable or timed out")

        import re as _re, json as _json
        role = "text"
        types: Dict[int, str] = {}
        m = _re.search(r"\{.*\}", resp, _re.DOTALL)
        if m:
            try:
                data = _json.loads(m.group())
                role = str(data.get("role", "text")).lower().strip()
                for item in data.get("blocks", []):
                    idx = int(item.get("n", 0)) - 1
                    bt = str(item.get("type", "")).lower().strip()
                    if 0 <= idx < len(blocks) and bt in VALID_TYPES:
                        types[idx] = bt
            except Exception as exc:
                logging.getLogger(__name__).debug("Agent block-type reply could not be parsed (%s)", type(exc).__name__)

        rebuilt = None
        # Rebuild the page structure per the agent's role decision (RFC 0001 §2.4:
        # absorbed blocks are tombstoned, not deleted).
        if role in ("title", "diagram", "table", "toc"):
            rebuilt = _rebuild_page(doc, blocks, role, page, types)

        refined = 0
        for idx, bt in types.items():
            b = blocks[idx]
            if getattr(b, "is_tombstoned", False):
                continue
            b.classification_confidence = 0.85
            b.update_confidence()
            if not b.metadata:
                b.metadata = {}
            b.metadata["llm_suggested_type"] = bt
            b.metadata["llm_model"] = model or ""
            refined += 1

        _persist_doc(job_id, doc)
        audit_logger.log("HITL_CORRECTION", "llm_agent", {
            "job_id": job_id, "mode": "page", "page": page,
            "role": role, "refined": refined, "rebuilt": rebuilt,
        })
        return {"status": "refined", "page": page, "role": role,
                "blocks": len(blocks), "refined": refined, "rebuilt": rebuilt}

    # TOC entry prefix: "Section 2", "Chapter III", "Appendix A", "1.2.3", "2.1"
    import re as _re_toc
    _RE_TOC_BOUNDARY = _re_toc.compile(
        r"\s+(?=(?:Section|Chapter|Appendix|Part|Глава|Раздел|Приложение)\b|\d+\.\d)",
        _re_toc.IGNORECASE,
    )
    _RE_TOC_PREFIX = _re_toc.compile(
        r"^(?:(?P<kind>Section|Chapter|Appendix|Part|Глава|Раздел|Приложение)\s+)?"
        r"(?:(?P<num>[A-Z0-9]+(?:\.\d+)*)\s+)?",
        _re_toc.IGNORECASE,
    )
    _ROMAN_CHARS = frozenset("ivxlcdm")

    def _split_toc_line(text: str) -> List[str]:
        """Split OCR-glued TOC lines at prefix boundaries ("Section 2 X 2.1 Y…")."""
        parts = _RE_TOC_BOUNDARY.split(text.strip())
        return [p.strip() for p in parts if p.strip()]

    def _parse_toc_entry(text: str) -> Dict[str, Any]:
        """Extract {level, number, title, target_page, display} from one entry."""
        t = text.strip()
        pm = _RE_TOC_PREFIX.match(t)
        kind = (pm.group("kind") or "").strip() if pm else ""
        num = (pm.group("num") or "").strip() if pm else ""
        rest = t[pm.end():] if pm else t
        page = None
        stripped_rest = rest.rstrip()
        i = len(stripped_rest)
        while i > 0 and stripped_rest[i - 1].isascii() and (
            stripped_rest[i - 1].isdigit() or stripped_rest[i - 1].lower() in _ROMAN_CHARS
        ):
            i -= 1
        candidate = stripped_rest[i:]
        before = stripped_rest[:i]
        is_page = bool(candidate) and (
            (candidate.isdigit() and len(candidate) <= 4)
            or (candidate.isalpha() and set(candidate.lower()) <= _ROMAN_CHARS)
        )
        if is_page and before and (before[-1].isspace() or before.endswith("..")) and before.strip(" .·—-"):
            page = candidate
            rest = before
        title = rest.strip(" .·—-").strip()
        try:
            page_num = int(page) if page and page.isdigit() else None
        except Exception:
            page_num = None
        level = 1 if not num or "." not in num else 1 + num.count(".")
        prefix = " ".join(x for x in (kind, num) if x).strip()
        display = f"{prefix}. {title}" if prefix and title else (prefix or title or t)
        if page_num is not None:
            display = f"{display} … {page_num}"
        return {"level": level, "number": prefix or None, "title": title,
                "target_page": page_num, "display": display}

    def _rebuild_page(doc: KnowledgeDocument, blocks: List[Any], role: str, page: int,
                      types: Optional[Dict[int, str]] = None) -> Optional[str]:
        """Reassemble a page's blocks into a title / diagram / table / toc structure."""
        from src.krm.models import (TitlePageBlock, DiagramBlock, TextLineInline,
                                     StyledTextSpan, VisualLayout, NormalizedRect)

        def _text(n: Any) -> str:
            if hasattr(n, "inlines"):
                return " ".join(s.text for i in (n.inlines or [])
                                for s in getattr(i, "spans", []) if hasattr(s, "text")).strip()
            return (getattr(n, "title", "") or "").strip()

        # Locate the parent container + insertion index of the first block.
        parent, first_idx = None, 0
        for c in doc.root_containers:
            stack = [(c, None)]
            while stack:
                node, par = stack.pop()
                if node is blocks[0] and par is not None:
                    parent = par
                    first_idx = par.children.index(node)
                for ch in getattr(node, "children", []) or []:
                    stack.append((ch, node))
        if parent is None:
            parent = doc.root_containers[0]

        region = NormalizedRect(0.0, 0.0, 1.0, 1.0)
        bbs = [getattr(getattr(b, "visual_layout", None), "bounding_box", None) for b in blocks]
        bbs = [b for b in bbs if b]
        if bbs:
            region = NormalizedRect(
                max(0.0, min(b.x0 for b in bbs) - 0.02), max(0.0, min(b.y0 for b in bbs) - 0.02),
                min(1.0, max(b.x1 for b in bbs) + 0.05), min(1.0, max(b.y1 for b in bbs) + 0.03))

        if role == "toc":
            # Skip if this page's parent already holds a TOC container — don't
            # nest a second "Оглавление" on repeat clicks.
            if getattr(parent, "semantic_type", "") == "toc":
                return "toc:already"
            # A TOC is a LIST, not paragraphs. Split glued OCR lines into entries
            # (e.g. "Section 2 X 2.1 Y 2.2 Z" → three items) and parse each entry
            # into level/number/title/page for the assembler.
            entries: List[Dict[str, Any]] = []
            for b in blocks:
                txt = _text(b)
                if not txt:
                    continue
                for e in _split_toc_line(txt):
                    parsed = _parse_toc_entry(e)
                    entries.append(parsed)

            new = ContainerUnit(title="Оглавление", level=2, semantic_type="toc")
            new.visual_layout = VisualLayout(bounding_box=region, page_or_screen_index=page)
            new.extraction_confidence = 0.95
            new.classification_confidence = 0.95
            new.confidence_score = 0.95
            for e in entries:
                target_page = e["target_page"]
                zero_based = target_page - 1 if isinstance(target_page, int) else None
                item = TocEntryBlock(
                    entry_text=e["display"],
                    chapter_number=e["number"],
                    target_page=zero_based,
                    visual_layout=VisualLayout(bounding_box=region, page_or_screen_index=page),
                    extraction_confidence=0.95,
                    classification_confidence=0.95,
                    confidence_score=0.95,
                )
                item.metadata = {
                    "llm_suggested_type": "toc_entry",
                    "llm_source": "PageAgent",
                    "toc": {"level": e["level"], "title": e["title"]},
                }
                new.children.append(item)
            parent.children.insert(min(first_idx, len(parent.children)), new)
            for b in blocks:
                b.is_tombstoned = True
                if not b.metadata:
                    b.metadata = {}
                b.metadata["tombstone_reason"] = f"page_agent_rebuilt:toc:{new.id}"
            return f"toc:{new.id}"
        if role == "title":
            new = TitlePageBlock(page_role="title")
            new.inlines = [TextLineInline(spans=[StyledTextSpan(text="\n".join(_text(b) for b in blocks if _text(b)))])]
            new.visual_layout = VisualLayout(bounding_box=region, page_or_screen_index=page)
        elif role == "diagram":
            new = DiagramBlock(
                labels=[{"text": _text(b), **{k: getattr(bb, k) for k in ("x0", "y0", "x1", "y1")}}
                        for b, bb in zip(blocks, bbs) if _text(b)],
                visual_layout=VisualLayout(bounding_box=region, page_or_screen_index=page))
        else:  # table — mark cells; spatial table build stays with TableDetector
            for b in blocks:
                if not b.metadata:
                    b.metadata = {}
                b.metadata["llm_suggested_type"] = "table_cell"
            return "table_cells_marked"

        new.extraction_confidence = 0.9
        new.classification_confidence = 0.9
        new.confidence_score = 0.9
        parent.children.insert(min(first_idx, len(parent.children)), new)
        for b in blocks:
            b.is_tombstoned = True
            if not b.metadata:
                b.metadata = {}
            b.metadata["tombstone_reason"] = f"page_agent_rebuilt:{role}:{new.id}"
        return f"{role}:{new.id}"

    # --- PyJobKit Executor Handlers & Queue Observability Endpoints ---

    async def _pjk_handle_import(
        _task_id: str, payload: Dict[str, Any], ctx: Any,
    ) -> Dict[str, Any]:
        job = _restore_import_job(payload)
        if job.status != JobStatus.COMPLETED:
            try:
                if "file_path" in payload:
                    await ctx.set_progress(0.05, message="Открытие файла...")
                    file_stream = open(payload["file_path"], "rb")
                else:
                    await ctx.set_progress(0.05, message="Загрузка из SEP...")
                    provider = _resolve_sep_provider(payload["provider_id"])
                    file_stream = await provider.get_file_stream(payload["file_id"])
                await _run_pipeline_background(job, file_stream, str(payload.get("ext") or ""))
            except Exception as exc:
                _fail_import(job.job_id, exc)
                raise
        await ctx.set_progress(1.0, message="done")
        return {"status": job.status.value, "job_id": job.job_id}

    async def _pjk_handle_translate(
        task_id: str, payload: Dict[str, Any], ctx: Any,
    ) -> Dict[str, Any]:
        from src.assembler.translator import (
            translate_document, translation_completeness, translation_targets,
        )

        job_id = str(payload["job_id"])
        target_lang = str(payload.get("target_lang") or "Russian")
        if translation_task_ids.get(job_id, task_id) != task_id:
            raise RuntimeError("Translation is already running for this document")
        stop = translation_runs.setdefault(job_id, threading.Event())
        translation_task_ids[job_id] = task_id
        try:
            doc = _settled_doc(job_id)
        except HTTPException:
            _clear_translation(job_id, stop)
            raise
        doc_lock = threading.Lock()
        loop = asyncio.get_running_loop()
        saved_at = [time.monotonic()]

        def _save() -> None:
            with doc_lock:
                if stop.is_set() or job_id not in job_manager._jobs:
                    return
                _persist_doc(job_id, doc)
                saved_at[0] = time.monotonic()

        def _on_progress(stats: Any) -> None:
            stage = f"Перевод: {stats.processed}/{stats.total}"
            ratio = stats.processed / stats.total if stats.total else 1.0
            progress_store[job_id] = {"step": stats.processed, "total": stats.total, "stage": stage}
            coro = ctx.set_progress(ratio, message=stage)
            try:
                fut = asyncio.run_coroutine_threadsafe(coro, loop)
                fut.add_done_callback(
                    lambda f: logging.getLogger(__name__).debug("translate progress failed: %s", f.exception())
                    if not f.cancelled() and f.exception() else None
                )
            except RuntimeError:
                coro.close()
            with doc_lock:
                should_save = time.monotonic() - saved_at[0] >= TRANSLATION_SAVE_EVERY
            if should_save:
                _save()

        async def _watch_cancel() -> None:
            while not stop.is_set():
                try:
                    if await ctx.is_cancelled():
                        stop.set()
                        return
                except Exception:
                    return
                await asyncio.sleep(1.0)

        def _run_sync() -> tuple[Dict[str, Any], Dict[str, Any]]:
            current = translation_targets()
            if not current:
                current = translation_targets(include_fallback=True)
            if not current:
                raise RuntimeError("No reachable translation agent")
            stats = translate_document(
                doc, target_lang, current, lock=doc_lock,
                on_progress=_on_progress, stop=stop,
            )
            idle = 0 if stats.done else 1
            while (stats.left or stats.failed) and not stop.is_set() and idle < 2:
                fresh = translation_targets()
                if not fresh or (fresh == current and not stats.done):
                    break
                current = fresh
                stats = translate_document(
                    doc, target_lang, current, lock=doc_lock,
                    on_progress=_on_progress, stop=stop,
                )
                idle = 0 if stats.done else idle + 1
            # Zero-loss rescue pass: include local Ollama fallback for any missed units.
            if (stats.left or stats.failed) and not stop.is_set():
                rescue = translation_targets(include_fallback=True)
                if rescue:
                    stats = translate_document(
                        doc, target_lang, rescue, lock=doc_lock,
                        on_progress=_on_progress, stop=stop,
                    )
            _save()
            completeness = translation_completeness(doc, target_lang)
            finished = not stop.is_set()
            if finished and not completeness["complete"]:
                pages_preview = ", ".join(map(str, completeness["missing_pages"][:5]))
                stage = (
                    f"Перевод завершён не полностью: {completeness['translated']}/{completeness['total']}"
                    + (f" (пропущено стр.: {pages_preview})" if pages_preview else "")
                )
            else:
                stage = "done" if finished else "stopped"
            progress = {
                "step": stats.processed,
                "total": stats.total,
                "stage": stage,
                "completeness": completeness,
            }
            audit_logger.log("TRANSLATION_REQUESTED", "api", {
                "job_id": job_id, "target_lang": target_lang, **stats.as_dict(),
                "coverage_pct": completeness["coverage_pct"],
            })
            return {
                "status": "completed" if finished else "stopped",
                **stats.as_dict(),
                "completeness": completeness,
            }, progress

        def release() -> None:
            translation_workers.discard(task_id)
            _clear_translation(job_id, stop)

        def release_after_cancellation(finished: asyncio.Task) -> None:
            release()
            if not finished.cancelled():
                if (error := finished.exception()) is not None:
                    logging.getLogger(__name__).error("Stopping translation failed: %s", error)
                else:
                    _, progress = finished.result()
                    progress_store[job_id] = {**progress, "stage": "stopped"}

        translation_workers.add(task_id)
        cancel_watcher = asyncio.create_task(_watch_cancel())
        worker = asyncio.create_task(asyncio.to_thread(_run_sync))
        try:
            result, progress = await asyncio.shield(worker)
            release()
            progress_store[job_id] = progress
            return result
        except asyncio.CancelledError:
            stop.set()
            # The worker thread still owns the document until it has saved the
            # units in flight. Its completion callback releases the reservation.
            worker.add_done_callback(release_after_cancellation)
            raise
        except Exception as e:
            logging.getLogger(__name__).exception("Translation job failed for %s", job_id)
            release()
            progress_store[job_id] = {"step": 0, "total": 1, "stage": "error", "error": str(e)}
            _save()
            raise
        finally:
            cancel_watcher.cancel()
            try:
                await cancel_watcher
            except BaseException:
                pass

    async def _pjk_handle_reconstruct_diagrams(
        _task_id: str, payload: Dict[str, Any], ctx: Any,
    ) -> Dict[str, Any]:
        return await _do_reconstruct_all(
            str(payload["job_id"]),
            str(payload.get("target_lang") or "Russian"),
            bool(payload.get("force", False)),
            ctx=ctx,
            page_indices=payload.get("page_indices"),
            preserve_geometry=bool(payload.get("preserve_geometry")),
        )

    async def _pjk_handle_assemble(
        _task_id: str, payload: Dict[str, Any], ctx: Any,
    ) -> Dict[str, Any]:
        return await _do_assemble_book(
            str(payload["job_id"]),
            str(payload.get("target_lang") or "Russian"),
            ctx=ctx,
        )

    pyjobkit_bridge.register_handler("import_upload", _pjk_handle_import)
    pyjobkit_bridge.register_handler("import_sep", _pjk_handle_import)
    pyjobkit_bridge.register_handler("translate", _pjk_handle_translate)
    pyjobkit_bridge.register_handler("reconstruct_diagrams", _pjk_handle_reconstruct_diagrams)
    pyjobkit_bridge.register_handler("assemble", _pjk_handle_assemble)
    def learning_imported():
        books = []
        for job_id, doc in docs_store.items():
            if doc.source_type != "pdf":
                continue
            job = job_manager.get_job(job_id)
            status = job.status if job else None
            state = {JobStatus.COMPLETED: "ready", JobStatus.FAILED: "unavailable",
                     JobStatus.CANCELLED: "unavailable"}.get(status, "processing")
            books.append({"book_id": job_id, "title": doc.title or "Untitled",
                          "sha256": getattr(doc.provenance_info, "source_sha256", None), "state": state,
                          "prepared_pdf_pages": len((doc.metadata or {}).get("page_sizes_pt") or [])})
        return books

    mcp_token = os.environ.get("KAE_LEARNING_MCP_TOKEN")
    router, learning_mcp = sft_router(pyjobkit_bridge, _settled_doc, _build_job_chunks, _open_source_pdf,
                                      learning_imported, enable_mcp=bool(mcp_token))
    app.include_router(router)
    def _serialize_corpus_page(doc: KnowledgeDocument) -> dict:
        return json.loads(json.dumps(_serialize_document(doc, for_storage=True), default=_krm_json_scalar))

    corpora, recover_corpora = corpus_router(pyjobkit_bridge, _serialize_corpus_page)
    app.include_router(corpora)
    if learning_mcp is not None:
        from src.api.learning_mcp import PrivateLearningTransport

        app.mount("/mcp", PrivateLearningTransport(learning_mcp.streamable_http_app(), mcp_token))

    @app.get("/api/v1/pyjobkit/status")
    async def get_pyjobkit_status() -> Dict[str, Any]:
        """Return live PyJobKit backend, worker, concurrency, and queue metrics."""
        return await pyjobkit_bridge.queue_stats()

    @app.get("/api/v1/pyjobkit/jobs/{task_id}")
    async def get_pyjobkit_job(task_id: str) -> Dict[str, Any]:
        """Inspect a persisted PyJobKit job record by its task UUID."""
        info = await pyjobkit_bridge.get_job_info(task_id)
        if info is None:
            raise HTTPException(status_code=404, detail="PyJobKit task not found")
        return info

    @app.post("/api/v1/pyjobkit/jobs/{task_id}/cancel")
    async def cancel_pyjobkit_job(task_id: str) -> Dict[str, Any]:
        """Cancel a queued or running PyJobKit task."""
        try:
            task_id = str(UUID(task_id))
        except ValueError:
            raise HTTPException(status_code=404, detail="PyJobKit task not found") from None
        for doc_id, tid in list(translation_task_ids.items()):
            if tid == task_id and doc_id in translation_runs:
                await _cancel_translation(doc_id, translation_runs[doc_id], task_id)
                break
        else:
            if not await pyjobkit_bridge.cancel_job(task_id):
                raise HTTPException(status_code=404, detail="PyJobKit task not found")
        return {"status": "cancel_requested", "task_id": task_id}

    # --- PyJobKit Reactive SSE and WebSocket Endpoints ---

    @app.get("/api/v1/jobs/stream")
    async def stream_jobs() -> StreamingResponse:
        """
        Server-Sent Events (SSE) endpoint broadcasting all PyJobKit job status and progress events.
        """
        async def event_generator() -> AsyncGenerator[str, None]:
            queue = pyjobkit_bridge.subscribe_global_events()
            yield ": connected\n\n"
            try:
                while True:
                    try:
                        event = await asyncio.wait_for(queue.get(), timeout=0.5)
                        yield f"data: {json.dumps(event)}\n\n"
                    except asyncio.TimeoutError:
                        yield ": keep-alive\n\n"
            except (asyncio.CancelledError, GeneratorExit):
                pass
            finally:
                pyjobkit_bridge.unsubscribe_global_events(queue)

        return StreamingResponse(
            event_generator(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    @app.websocket("/api/v1/ws/jobs/{job_id}")
    async def websocket_job_status(websocket: WebSocket, job_id: str) -> None:
        """
        WebSocket endpoint tracking real-time status and progress events for a specific PyJobKit job_id.
        """
        await websocket.accept()
        queue = pyjobkit_bridge.subscribe_job_events(job_id)

        try:
            while True:
                event = await queue.get()
                await websocket.send_json(event)
                if event.get("event") in ("job_completed", "job_failed"):
                    break
        except WebSocketDisconnect:
            pass
        except Exception as exc:
            logging.getLogger(__name__).debug("Job progress socket send failed (%s)", type(exc).__name__)
        finally:
            pyjobkit_bridge.unsubscribe_job_events(job_id, queue)

    return app


# Default singleton app instance
app = create_app()
