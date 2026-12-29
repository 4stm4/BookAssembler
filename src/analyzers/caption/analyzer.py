"""caption: The analyzer itself: orchestration and KRM writes."""

from typing import Any, Dict, List, Optional, Tuple
from src.analyzers.base import AnalyzerManifest, BaseAnalyzer, KRMPermission, RGPermission
from src.graph.knowledge_graph import KnowledgeGraph
from src.graph.reading_graph import ReadingGraph
from src.krm.models import (
    CaptionBlock,
    ContainerUnit,
    FigureBlock,
    KnowledgeDocument,
    ParagraphBlock,
    StyledTextSpan,
    TableBlock,
    TextLineInline,
    UnknownBlock,
)

from src.analyzers.caption.signals import _CAPTION_RE, _EXAMPLE_HEADING_RE, _TARGET_TYPE_MAP
from src.analyzers.caption.rules import _find_nearest_target, _get_text

class CaptionAnalyzer(BaseAnalyzer):
    def __init__(self) -> None:
        super().__init__(
            AnalyzerManifest(
                name="CaptionAnalyzer",
                version="1.0.0",
                description="Detects captions and links them to figures/tables/examples",
                krm_permissions={KRMPermission.READ, KRMPermission.TRANSFORM_NODE},
                rg_permissions={RGPermission.READ},
                kg_permissions=set(),
                depends_on=["NormalizationAnalyzer", "TableDetectorAnalyzer"],
            )
        )

    def run(
        self,
        doc: KnowledgeDocument,
        rg: ReadingGraph,
        kg: KnowledgeGraph,
        context: Optional[Dict[str, Any]] = None,
    ) -> None:
        for container in doc.root_containers:
            self._process_container(container)

    def _process_container(self, container: ContainerUnit) -> None:
        if getattr(container, "is_tombstoned", False):
            return
        # Tag example containers
        if _EXAMPLE_HEADING_RE.match(container.title or ""):
            container.semantic_type = "example"
            container.classification_confidence = max(
                container.classification_confidence, 0.85
            )
            container.update_confidence()

        for child in list(container.children):
            if isinstance(child, ContainerUnit) and not getattr(child, "is_tombstoned", False):
                self._process_container(child)

        replacements: Dict[int, CaptionBlock] = {}

        for idx, child in enumerate(container.children):
            if type(child) not in (ParagraphBlock, UnknownBlock) or child.is_tombstoned:
                # A tombstoned block was removed by an earlier analyzer
                # (ephemera, table absorption, …); reclassifying it here would
                # resurrect it and trip the No Silent Deletions guard
                # (RFC 0001 §2.4).
                continue
            text = _get_text(child).strip()
            match = _CAPTION_RE.match(text)
            if not match:
                continue

            keyword = match.group(1).lower()
            label_num = match.group(2)
            description = match.group(3).strip()
            target_type = _TARGET_TYPE_MAP.get(keyword, "figure")

            target_id = _find_nearest_target(
                container.children, idx, target_type
            )

            caption = CaptionBlock(
                caption_text=text,
                target_type=target_type,
                label_number=label_num,
                target_block_id=target_id,
                parent_container_id=container.id,
                provenance_info=child.provenance_info,
                visual_layout=child.visual_layout,
                extraction_confidence=child.extraction_confidence,
                classification_confidence=0.90,
                # what was read of it before - its lines as printed on a
                # scanned page (PrintedLinesAnalyzer) - is still its own
                metadata=dict(child.metadata or {}),
            )
            caption.id = child.id  # RFC 0001 §2.3: reclassification keeps identity
            caption.update_confidence()
            replacements[idx] = caption

            # Link caption to target block
            if target_id:
                for c in container.children:
                    if getattr(c, "id", None) == target_id:
                        if hasattr(c, "caption_id"):
                            c.caption_id = caption.id
                        break

        if replacements:
            new_children = []
            for idx, child in enumerate(container.children):
                if idx in replacements:
                    new_children.append(replacements[idx])
                else:
                    new_children.append(child)
            container.children = new_children
