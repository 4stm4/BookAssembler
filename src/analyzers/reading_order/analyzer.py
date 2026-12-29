"""reading_order: The analyzer itself: orchestration and KRM writes."""

import logging
from typing import Any, Dict, List, Optional
from src.analyzers.base import AnalyzerManifest, BaseAnalyzer, KRMPermission, RGPermission
from src.graph.knowledge_graph import KnowledgeGraph
from src.graph.reading_graph import CyclicReadingPathError, ReadingGraph, ReadingTrack

log = logging.getLogger(__name__)
from src.krm.models import (
    BaseKRMNode,
    CodeBlock,
    ContainerUnit,
    FigureBlock,
    FootnoteRefSpan,
    FormulaBlock,
    InlineUnit,
    KnowledgeDocument,
    ParagraphBlock,
    StructuralUnit,
    TableBlock,
)

from src.analyzers.reading_order.signals import _LEAF_TYPES

class ReadingOrderAnalyzer(BaseAnalyzer):
    def __init__(self) -> None:
        super().__init__(
            AnalyzerManifest(
                name="ReadingOrderAnalyzer",
                version="1.0.0",
                description="Builds reading order edges from document structure",
                krm_permissions={KRMPermission.READ},
                rg_permissions={RGPermission.MUTATE_EDGES},
                kg_permissions=set(),
                depends_on=[],
            )
        )

    def run(
        self,
        doc: KnowledgeDocument,
        rg: ReadingGraph,
        kg: KnowledgeGraph,
        context: Optional[Dict[str, Any]] = None,
    ) -> None:
        leaves: List[StructuralUnit] = []
        footnote_refs: List[tuple] = []  # (parent_block_id, footnote_id)

        def _collect(node: BaseKRMNode, parent_block_id: str = "") -> None:
            if getattr(node, "is_tombstoned", False):
                # Superseded content (e.g. blocks PageAgent folded into a
                # TableBlock) stays in the tree for provenance but must never
                # occupy the reading flow — RFC 0001 §2.4.
                return
            if isinstance(node, ContainerUnit):
                for child in node.children:
                    _collect(child, parent_block_id)
            elif isinstance(node, _LEAF_TYPES):
                leaves.append(node)  # type: ignore[arg-type]
                if isinstance(node, ParagraphBlock):
                    for inline in node.inlines:
                        for span in inline.spans:
                            if isinstance(span, FootnoteRefSpan) and span.footnote_id:
                                footnote_refs.append((node.id, span.footnote_id))

        for container in doc.root_containers:
            _collect(container)

        # MAIN_FLOW edges between consecutive leaf blocks
        for i in range(1, len(leaves)):
            rg.add_step(
                leaves[i - 1].id,
                leaves[i].id,
                track=ReadingTrack.MAIN_FLOW,
                confidence=1.0,
                analyzer_name=self.manifest.name,
            )

        # CAPTION_FLOW for figures and tables with captions (only when target is live)
        live_ids = {leaf.id for leaf in leaves}
        for leaf in leaves:
            if (
                isinstance(leaf, (FigureBlock, TableBlock))
                and leaf.caption_id
                and leaf.caption_id in live_ids
                and leaf.caption_id != leaf.id
            ):
                try:
                    rg.add_step(
                        leaf.id,
                        leaf.caption_id,
                        track=ReadingTrack.CAPTION_FLOW,
                        confidence=1.0,
                        analyzer_name=self.manifest.name,
                    )
                except CyclicReadingPathError:
                    log.warning("Skipping cyclic CAPTION_FLOW edge %s -> %s", leaf.id, leaf.caption_id)

        # FOOTNOTE_FLOW (only when target footnote is live)
        for block_id, footnote_id in footnote_refs:
            if footnote_id not in live_ids or footnote_id == block_id:
                continue
            try:
                rg.add_step(
                    block_id,
                    footnote_id,
                    track=ReadingTrack.FOOTNOTE_FLOW,
                    confidence=0.9,
                    analyzer_name=self.manifest.name,
                )
            except CyclicReadingPathError:
                log.warning("Skipping cyclic FOOTNOTE_FLOW edge %s -> %s", block_id, footnote_id)
