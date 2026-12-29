"""Select complete KRM chunks and bind their evidence to original PDF pages."""

import hashlib
import json
import logging
import re
import unicodedata
from pathlib import Path
from typing import Any

from src.ai_layer.chunker import _extract_text_from_node
from src.ai_layer.models import AIContextChunk
from src.artifacts.store import sha256_file
from src.eval.sft_models import Material, Selection, SourceRef
from src.krm.models import KnowledgeDocument
from src.krm.traversal import walk

PROCESSING_VERSION = "krm-semantic-chunk-sft-1"
WORD = re.compile(r"[^\W_]+", re.UNICODE)
CONCEPT_WORDS = {"truth", "negation", "negative", "opposite", "situation", "contradictory", "infer"}

# Descriptions transcribed from the title and copyright pages of these exact files.
INITIAL_CORPUS = {
    "cfaf575e582cb022bcdb4e429f14257d4d8ce6f18e1a128182f1034aaf8a4a35": (
        "Analyzing Meaning: An Introduction to Semantics and Pragmatics", "Paul R. Kroeger", "3rd edition (2022)"),
    "a7f9db195003f807e022f274cfaeed2c6a347d422c02cd44f91dccaad4288eec": (
        "Practical Foundations for Programming Languages", "Robert Harper", "2nd edition, abbreviated preview (2016)"),
    "868adc5f0ef6630366b122d88d691acfbe8339978b4ec3f38fca5e231f135791": (
        "Information Theory, Inference, and Learning Algorithms", "David J. C. MacKay", "Version 7.2, fourth printing (2005)"),
    "88d0362c3bcb62a0cd09403fb80fd15e778dd53566943912ab1047cda3ff5c79": (
        "Speech and Language Processing", "Daniel Jurafsky; James H. Martin", "3rd edition draft, 2026-08-19"),
}


def canonical_bytes(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def digest(value: Any) -> str:
    return hashlib.sha256(canonical_bytes(value)).hexdigest()


def words(value: str) -> list[str]:
    text = unicodedata.normalize("NFKC", value).casefold().replace("\u00ad", "")
    text = re.sub(r"(?<=\w)-\s*\n\s*(?=\w)", "", text)
    return WORD.findall(text)


def contains_quote(text: str, quote: str) -> bool:
    tokens = words(quote)
    return len(tokens) >= 4 and f" {' '.join(tokens)} " in f" {' '.join(words(text))} "


def describe_pdf(pdf, fallback_title: str) -> dict:
    if pdf.stream is not None:
        sha = hashlib.sha256(pdf.stream).hexdigest()
    else:
        sha = sha256_file(pdf.name)
    meta = pdf.metadata or {}
    identity = INITIAL_CORPUS.get(sha)
    if identity is None:
        identity = ((meta.get("title") or "").strip() or fallback_title,
                    (meta.get("author") or "").strip() or None, None)
    title, author, edition = identity
    return {"sha256": sha, "title": title, "author": author, "edition": edition, "pdf_pages": len(pdf)}


def list_corpus(root: Path | None) -> list[dict]:
    if root is None or not root.is_dir():
        return []
    import pymupdf

    descriptions = []
    for path in sorted(root.glob("*.pdf")):
        try:
            with pymupdf.open(path) as pdf:
                descriptions.append({**describe_pdf(pdf, path.stem), "file": path.name})
        except Exception as exc:
            logging.getLogger(__name__).warning("Skipping unreadable corpus PDF %s: %s", path.name, exc)
    return descriptions


def section_options(chunks: list[AIContextChunk]) -> list[dict]:
    sections: dict[str, dict] = {}
    for chunk in chunks:
        section = sections.setdefault(chunk.parent_container_id, {
            "id": chunk.parent_container_id,
            "path": chunk.breadcrumbs.container_path if chunk.breadcrumbs else [],
            "pages": set(), "chunks": 0,
        })
        section["chunks"] += 1
        section["pages"].update(loc["page"] + 1 for loc in chunk.source_locations if isinstance(loc.get("page"), int))
    return [{**section, "pages": sorted(section["pages"])} for section in sections.values()]


def _page_selected(chunk: AIContextChunk, selection: Selection) -> bool:
    if selection.section_ids and chunk.parent_container_id not in selection.section_ids:
        return False
    if selection.first_page is None and selection.last_page is None:
        return True
    pages = [loc.get("page") for loc in chunk.source_locations]
    first = selection.first_page or 1
    last = selection.last_page or float("inf")
    return bool(pages) and all(isinstance(p, int) and first <= p+1 <= last for p in pages)


def _anchor(node_text: str, page_text: str) -> tuple[str, bool]:
    # Keep the original wording for human review; normalize only to find the quote.
    clean = re.sub(r"(?<=\w)-\s*\n\s*(?=\w)", "", node_text)
    clean = " ".join(clean.split())
    matches = list(WORD.finditer(clean))
    normalized_page = f" {' '.join(words(page_text))} "
    candidates = []
    for start in range(len(matches)):
        stop = min(start+15, len(matches))
        if stop-start < 4:
            break
        excerpt = clean[matches[start].start():matches[stop-1].end()]
        tokens = words(excerpt)
        if f" {' '.join(tokens)} " in normalized_page:
            candidates.append((sum(token in CONCEPT_WORDS for token in tokens), -start, excerpt))
    if candidates:
        return max(candidates)[2], True
    return clean[:200], False


def _issues(chunk: AIContextChunk, nodes: dict) -> list[str]:
    reasons = []
    text = chunk.text_content
    if "\ufffd" in text or "\x00" in text:
        reasons.append("Damaged text extraction")
    if chunk.chunk_type == "formula" and text.count("{") != text.count("}"):
        reasons.append("Unbalanced formula")
    for node_id in chunk.source_krm_ids:
        node = nodes.get(node_id)
        metadata = getattr(node, "metadata", None) or {}
        if metadata.get("ocr_no_text") or metadata.get("needs_ocr_review") or metadata.get("reviewed_source_region"):
            reasons.append("Original scan needs content verification")
        if chunk.chunk_type in {"table", "formula", "code"} and getattr(node, "extraction_confidence", 1.0) < .6:
            reasons.append("Low-confidence technical block")
    if len(text) > 12_000:
        reasons.append("Whole chunk exceeds generation context budget")
    return sorted(set(reasons))


def prepare_material(doc: KnowledgeDocument, chunks: list[AIContextChunk], selection: Selection, pdf) -> tuple[dict, list[Material]]:
    description = describe_pdf(pdf, doc.title)
    expected = getattr(doc.provenance_info, "source_sha256", "")
    if expected and expected != description["sha256"]:
        raise ValueError("The source PDF no longer matches the imported document")
    nodes = {node.id: node for node in walk(doc)}
    page_cache: dict[int, tuple[str, str | None]] = {}
    has_printed_labels = bool(pdf.get_page_labels())
    selected = []
    for chunk in chunks:
        if not _page_selected(chunk, selection):
            continue
        section = chunk.breadcrumbs.container_path if chunk.breadcrumbs else []
        refs = []
        for loc in chunk.source_locations:
            page_index = loc.get("page")
            node = nodes.get(loc["krm_id"])
            if not isinstance(page_index, int) or not 0 <= page_index < len(pdf):
                page_index = None
            if page_index is not None and page_index not in page_cache:
                page = pdf[page_index]
                label = page.get_label() if has_printed_labels else None
                bbox_text = page.get_text()
                page_cache[page_index] = (bbox_text, label or None)
            page_text, label = page_cache.get(page_index, ("", None))
            anchor, verified = _anchor(_extract_text_from_node(node) if node is not None else "", page_text)
            refs.append(SourceRef(
                document_id=selection.document_id, pdf_sha256=description["sha256"], title=description["title"],
                author=description["author"], edition=description["edition"], section=section, krm_id=loc["krm_id"],
                pdf_page=page_index+1 if page_index is not None else None, printed_page=label, bbox=loc.get("bbox"),
                anchor=anchor, anchor_verified=verified, processing_version=PROCESSING_VERSION,
            ))
        issues = _issues(chunk, nodes)
        if not refs or not all(ref.anchor_verified for ref in refs):
            issues.append("Some extracted text has no matching PDF anchor")
        source_key = [(ref.pdf_page, ref.bbox, ref.anchor) for ref in refs]
        material_id = digest([description["sha256"], section, source_key, chunk.text_content, PROCESSING_VERSION])
        selected.append(Material(material_id=material_id, text=chunk.text_content, kind=chunk.chunk_type,
                                 source_refs=refs, extraction_issues=issues))
    description["document_id"] = selection.document_id
    description["selection"] = selection.model_dump()
    return description, selected
