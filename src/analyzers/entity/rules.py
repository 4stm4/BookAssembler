"""entity: Pure decision logic — no KRM writes, no I/O."""

from src.analyzers.entity.signals import _HEX_RE, _INSTRUCTION_RE, _PATTERNS, _REGISTER_RE
import re
from typing import Any, Dict, List, Optional
from src.graph.knowledge_graph import EntityType, KGEntityNode, KnowledgeGraph, RelationType
from src.krm.models import (
    BaseKRMNode,
    ContainerUnit,
    InlineUnit,
    KnowledgeDocument,
    ParagraphBlock,
    SpanUnit,
    TableBlock,
    UnknownBlock,
)

def _collect_spans(doc: KnowledgeDocument) -> List[SpanUnit]:
    spans: List[SpanUnit] = []

    def _walk(node: BaseKRMNode) -> None:
        if getattr(node, "is_tombstoned", False):
            return
        if isinstance(node, SpanUnit):
            spans.append(node)
        elif isinstance(node, ContainerUnit):
            for child in node.children:
                _walk(child)
        elif isinstance(node, (ParagraphBlock, UnknownBlock)):
            for inline in node.inlines:
                _walk(inline)
        elif isinstance(node, InlineUnit):
            for s in node.spans:
                _walk(s)
        elif isinstance(node, TableBlock):
            for row in node.grid:
                for cell in row:
                    if getattr(cell, "is_tombstoned", False):
                        continue
                    for content_node in cell.content:
                        _walk(content_node)

    for container in doc.root_containers:
        _walk(container)
    return spans
