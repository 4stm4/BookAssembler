"""Preserve a verified source region when its OCR has lost technical content."""

from collections.abc import Callable

from src.krm.identity import derive_composite_id
from src.krm.models import (
    CodeBlock,
    ContainerUnit,
    FigureBlock,
    FormulaBlock,
    KnowledgeDocument,
    NormalizedRect,
    ParagraphBlock,
    StructuralUnit,
    TableBlock,
    VisualLayout,
)


def preserve_source_region(doc: KnowledgeDocument, page: int, region: NormalizedRect) -> FigureBlock:
    """Display the reviewed original in place of damaged OCR."""
    scan = FigureBlock()
    replace_reviewed_region(doc, page, region, scan)
    scan.metadata["reviewed_source_region"] = scan.metadata["supersedes_ocr"]
    return scan


def replace_reviewed_region(
    doc: KnowledgeDocument, page: int, region: NormalizedRect, replacement: StructuralUnit,
    *, replace_source_scan: bool = False, persist: Callable[[], None] | None = None,
) -> None:
    """Replace damaged OCR in assembly, retaining the original nodes and provenance."""
    candidates = []

    def collect(container: ContainerUnit) -> None:
        for block in container.children:
            if block.is_tombstoned:
                continue
            if isinstance(block, ContainerUnit):
                collect(block)
            elif type(block) in (CodeBlock, ParagraphBlock, FormulaBlock, TableBlock) or isinstance(block, FigureBlock):
                layout = block.visual_layout
                if layout is None or layout.page_or_screen_index != page:
                    continue
                box = layout.bounding_box
                if box and (region.x0 <= (box.x0 + box.x1) / 2 <= region.x1
                            and region.y0 <= (box.y0 + box.y1) / 2 <= region.y1):
                    candidates.append((container, block))

    for root in doc.root_containers:
        collect(root)
    if not candidates:
        raise ValueError("No live OCR blocks in the source region")
    for _, node in candidates:
        box = node.visual_layout.bounding_box
        covered = region.x0 <= box.x0 and region.y0 <= box.y0 and region.x1 >= box.x1 and region.y1 >= box.y1
        if replace_source_scan and not covered:
            raise ValueError("The source region only covers part of an existing block")
        if not (node.metadata or {}).get("supersedes_ocr"):
            continue
        if not (replace_source_scan and type(node) is FigureBlock and node.metadata.get("reviewed_source_region")
                and covered):
            raise ValueError("The source region has already been reviewed")

    parent, first = candidates[0]
    block_ids = [node.id for _, node in candidates]
    provenance_ids = list(dict.fromkeys(
        prior_id for _, node in candidates
        for prior_id in (node.id, *((node.metadata or {}).get("supersedes_ocr") or ()))
    ))
    replacement.id = derive_composite_id("reviewed-source-region", *block_ids)
    replacement.visual_layout = VisualLayout(bounding_box=region, page_or_screen_index=page)
    replacement.provenance_info = first.provenance_info
    replacement.metadata = dict(replacement.metadata or {}, supersedes_ocr=provenance_ids)
    index = next(i for i, node in enumerate(parent.children) if node is first)
    parent.children.insert(index, replacement)
    old_metadata = [(node, node.metadata) for _, node in candidates]
    try:
        for node, metadata in old_metadata:
            node.is_tombstoned = True
            node.metadata = dict(metadata or {}, tombstone_reason=f"reviewed_source_region:{replacement.id}")
        if persist is not None:
            persist()
    except Exception:
        parent.children.pop(index)
        for node, metadata in old_metadata:
            node.is_tombstoned = False
            node.metadata = metadata
        raise
