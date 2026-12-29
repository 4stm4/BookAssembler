"""theorem: The analyzer itself: orchestration and KRM writes."""

from src.analyzers.access import first_span_text
from typing import Any, Dict, List, Optional, Tuple
from src.analyzers.base import (
    AnalyzerManifest,
    BaseAnalyzer,
    KGPermission,
    KRMPermission,
)
from src.graph.knowledge_graph import KnowledgeGraph
from src.graph.reading_graph import ReadingGraph
from src.krm.identity import derive_composite_id
from src.krm.models import (
    ContainerUnit,
    ExampleSpec,
    KnowledgeDocument,
    ParagraphBlock,
    ProofSpec,
    RemarkSpec,
    TheoremSpec,
    UnknownBlock,
)

from src.analyzers.theorem.signals import _EXAMPLE_RE, _PROOF_END_MARKERS, _PROOF_RE, _REMARK_RE, _THEOREM_RE, _THEOREM_TYPES

class TheoremDetectorAnalyzer(BaseAnalyzer):
    def __init__(self) -> None:
        super().__init__(
            AnalyzerManifest(
                name="TheoremDetectorAnalyzer",
                version="1.0.0",
                description="Detect theorem/proof/example/remark environments and attach SemanticUnit decorators",
                krm_permissions={
                    KRMPermission.READ,
                    KRMPermission.INSERT,
                    KRMPermission.MUTATE_ATTRIBUTES,
                },
                rg_permissions=set(),
                kg_permissions={KGPermission.READ},
                depends_on=["NormalizationAnalyzer", "HeadingAnalyzer"],
            )
        )

    def run(
        self,
        doc: KnowledgeDocument,
        rg: ReadingGraph,
        kg: KnowledgeGraph,
        context: Optional[Dict[str, Any]] = None,
    ) -> None:
        for root in doc.root_containers:
            self._process(root, doc)

    def _process(self, container: ContainerUnit, doc: KnowledgeDocument) -> None:
        for child in container.children:
            if isinstance(child, ContainerUnit):
                self._process(child, doc)

        last_theorem_id = ""
        active_env: Optional[str] = None
        active_id: str = ""

        for child in container.children:
            if not isinstance(child, (ParagraphBlock, UnknownBlock)) or child.is_tombstoned:
                active_env = None
                continue
            if type(child) not in (ParagraphBlock, UnknownBlock):
                active_env = None
                continue

            text = first_span_text(child)
            if not text:
                continue

            # Check for proof end markers in any context
            text_lower = text.strip().rstrip(".").lower()
            if active_env == "proof" and text_lower in _PROOF_END_MARKERS:
                child.metadata = child.metadata or {}
                child.metadata["semantic_decorator"] = "proof_body"
                child.metadata["proof_end"] = True
                child.metadata["belongs_to"] = active_id
                active_env = None
                continue

            m = _THEOREM_RE.match(text)
            if m:
                kw = m.group("keyword").lower()
                stype = _THEOREM_TYPES.get(kw, "theorem")
                spec = TheoremSpec(
                    id=derive_composite_id("theorem", child.id, stype),
                    target_block_id=child.id,
                    statement_type=stype,
                    name=m.group("name") or "",
                    number=m.group("number") or "",
                )
                child.metadata = child.metadata or {}
                child.metadata["semantic_decorator"] = "theorem"
                child.metadata["statement_type"] = stype
                if m.group("number"):
                    child.metadata["theorem_number"] = m.group("number")
                if m.group("name"):
                    child.metadata["theorem_name"] = m.group("name")
                doc.semantic_units.append(spec)
                last_theorem_id = child.id
                active_env = "theorem"
                active_id = child.id
                continue

            m = _PROOF_RE.match(text)
            if m:
                spec = ProofSpec(
                    id=derive_composite_id("proof", child.id),
                    target_block_id=child.id,
                    proved_statement_id=last_theorem_id,
                )
                child.metadata = child.metadata or {}
                child.metadata["semantic_decorator"] = "proof"
                doc.semantic_units.append(spec)
                active_env = "proof"
                active_id = child.id
                continue

            m = _EXAMPLE_RE.match(text)
            if m:
                spec = ExampleSpec(
                    id=derive_composite_id("example", child.id),
                    target_block_id=child.id,
                    name=m.group("name") or "",
                    number=m.group("number") or "",
                )
                child.metadata = child.metadata or {}
                child.metadata["semantic_decorator"] = "example"
                doc.semantic_units.append(spec)
                active_env = "example"
                active_id = child.id
                continue

            m = _REMARK_RE.match(text)
            if m:
                spec = RemarkSpec(
                    id=derive_composite_id("remark", child.id),
                    target_block_id=child.id,
                    name=m.group("name") or "",
                    number=m.group("number") or "",
                )
                child.metadata = child.metadata or {}
                child.metadata["semantic_decorator"] = "remark"
                doc.semantic_units.append(spec)
                active_env = "remark"
                active_id = child.id
                continue

            # Cross-block context: continuation of an active environment
            if active_env:
                child.metadata = child.metadata or {}
                child.metadata["semantic_decorator"] = f"{active_env}_body"
                child.metadata["belongs_to"] = active_id
