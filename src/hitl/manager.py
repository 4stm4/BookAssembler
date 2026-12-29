"""
Human-in-the-Loop & Interactive Ground Truth Engine for Knowledge Assembly Engine (KAE).

Implements CorrectionStatus, HITLTaskItem, and HITLManager according to RFC 0016.

Guarantees:
- Strict typing (100% mypy --strict compatible)
- Standard library dependencies only (dataclasses, enum, typing, uuid)
- Preserves full audit lineage via ProvenanceTracker without overwriting history
"""

import copy
from dataclasses import dataclass, field
from enum import Enum
import math
from typing import Any, Dict, List, Optional
from uuid import uuid4

from src.krm.models import BaseKRMNode, KnowledgeDocument
from src.krm.traversal import walk
from src.provenance.models import ProvenanceTracker, SourceLocation, TransformationStep


# Attributes a human reviewer may set directly on a KRM node. Anything else in
# a correction payload is stored under node.metadata instead of being written
# through setattr — the endpoint takes the payload straight from the request
# body, and an unfiltered setattr let a client rewrite `id`, flip
# `is_tombstoned`, or replace `children`/`inlines` with arbitrary values,
# breaking node identity and KRM invariants (RFC 0002 §inv3/§inv4).
_CORRECTABLE_FIELDS = frozenset({
    "text", "title", "caption_text", "entry_text", "raw_text", "code_text",
    "pseudocode", "latex_expression", "definition_text", "message_text",
    "term", "marker", "label",
    "programming_language", "list_style", "kind", "severity", "ephemera_type",
    "sidebar_type", "statement_type", "page_role", "target_type",
    "algorithm_name", "algorithm_number", "formula_number", "chapter_number",
    "is_bold", "is_italic",
    "confidence_score", "extraction_confidence", "classification_confidence",
})


class CorrectionStatus(Enum):
    """
    Status lifecycle for Human-in-the-Loop correction task items.
    """
    PENDING_HUMAN_REVIEW = "PENDING_HUMAN_REVIEW"
    APPROVED_BY_HUMAN = "APPROVED_BY_HUMAN"
    REJECTED_BY_HUMAN = "REJECTED_BY_HUMAN"
    AUTO_ACCEPTED = "AUTO_ACCEPTED"


@dataclass
class HITLTaskItem:
    """
    Interactive task item representing a KRM node flagged for human review or correction.
    """
    target_krm_id: str
    current_confidence: float
    suggested_fix: Dict[str, Any] = field(default_factory=dict)
    status: CorrectionStatus = CorrectionStatus.PENDING_HUMAN_REVIEW
    reviewer_id: Optional[str] = None
    task_id: str = field(default_factory=lambda: str(uuid4()))
    correction_history: List[Dict[str, Any]] = field(default_factory=list)


class HITLManager:
    """
    Manager for interactive Ground Truth queue, low-confidence node flagging, and human edits.
    """

    def __init__(self) -> None:
        self._tasks: Dict[str, HITLTaskItem] = {}

    def flag_low_confidence_nodes(
        self, doc: KnowledgeDocument, threshold: float = 0.80
    ) -> List[HITLTaskItem]:
        """
        Scans all nodes in a KnowledgeDocument and flags nodes with confidence < threshold.
        """
        flagged_items: List[HITLTaskItem] = []
        nodes = self._get_all_nodes(doc)

        for node in nodes:
            if not node.is_tombstoned and node.confidence_score < threshold:
                task = HITLTaskItem(
                    target_krm_id=node.id,
                    current_confidence=node.confidence_score,
                    suggested_fix={},
                    status=CorrectionStatus.PENDING_HUMAN_REVIEW,
                )
                self._tasks[task.task_id] = task
                flagged_items.append(task)

        return flagged_items

    def flag_desynchronized_nodes(
        self, doc: KnowledgeDocument, wer_threshold: float = 0.15
    ) -> List[HITLTaskItem]:
        """
        Queues translated segments whose technical drift exceeds the threshold
        (RFC 0015 §4). Drift is recorded per segment by the translator; a segment
        that lost mnemonics, register names or formulas needs a human even when
        the node's own confidence is high.
        """
        flagged_items: List[HITLTaskItem] = []

        for node in self._get_all_nodes(doc):
            if node.is_tombstoned:
                continue
            translations = (node.metadata or {}).get("translations") or {}
            for target_lang, segment in translations.items():
                drift = (segment or {}).get("drift") or {}
                wer = float(drift.get("protected_token_wer", 0.0))
                if wer <= wer_threshold:
                    continue
                task = HITLTaskItem(
                    target_krm_id=node.id,
                    current_confidence=node.confidence_score,
                    suggested_fix={
                        "reason": "DESYNC_TEXT_DRIFT",
                        "target_lang": target_lang,
                        "protected_token_wer": wer,
                    },
                    status=CorrectionStatus.PENDING_HUMAN_REVIEW,
                )
                self._tasks[task.task_id] = task
                flagged_items.append(task)

        return flagged_items

    def apply_human_correction(
        self,
        doc: KnowledgeDocument,
        task_id: str,
        correction_payload: Dict[str, Any],
        reviewer_id: str,
        tracker: Optional[ProvenanceTracker] = None,
    ) -> None:
        """
        Applies human correction payload to the target node, updates status, and records provenance step.
        """
        task = self._tasks.get(task_id)
        if task is None:
            raise KeyError(f"HITL task with ID '{task_id}' not found")

        node = self._find_node_by_id(doc, task.target_krm_id)
        if node is None:
            raise KeyError(f"Target KRM node '{task.target_krm_id}' not found in document")

        input_snapshot = f"Node(id={node.id}, confidence={node.confidence_score}, metadata={node.metadata})"

        before_state = {
            "confidence_score": node.confidence_score,
            "metadata": copy.deepcopy(node.metadata) if node.metadata else {},
        }
        for key in correction_payload:
            if key != "rejected" and hasattr(node, key):
                before_state[key] = copy.deepcopy(getattr(node, key))

        # Validate scalar field updates up front so a bad type never leaves the
        # node partially mutated. Reject dangerous metadata keys that bypass
        # extraction/sanitization pipelines.
        raw_rejected = correction_payload.get("rejected", False)
        if not isinstance(raw_rejected, bool):
            raise ValueError("HITL correction 'rejected' must be a boolean")
        is_rejected = raw_rejected
        _FORBIDDEN_METADATA_KEYS = frozenset({
            "latex", "tikz", "translations", "printed_ink", "printed_lines",
            "active_skills", "technical_recognition", "diagram_model",
            "diagram_label_localizations",
        })
        _CONFIDENCE_FIELDS = frozenset({"confidence_score", "extraction_confidence", "classification_confidence"})
        prepared_attrs: Dict[str, Any] = {}
        prepared_meta: Dict[str, Any] = {}
        if not is_rejected:
            for key, value in correction_payload.items():
                if key == "rejected":
                    continue
                if key == "metadata":
                    if not isinstance(value, dict):
                        raise ValueError(
                            f"HITL correction for 'metadata' expects dict, got {type(value).__name__}"
                        )
                    bad_keys = sorted((k for k in value if str(k) in _FORBIDDEN_METADATA_KEYS), key=str)
                    if bad_keys:
                        raise ValueError(f"HITL correction cannot overwrite protected metadata keys: {bad_keys}")
                    prepared_meta.update(value)
                    continue
                if key in _CORRECTABLE_FIELDS and hasattr(node, key):
                    current = getattr(node, key)
                    if isinstance(current, bool):
                        if not isinstance(value, bool):
                            raise ValueError(
                                f"HITL correction for '{key}' expects bool, got {type(value).__name__}"
                            )
                    elif isinstance(current, (int, float)):
                        if isinstance(value, bool) or not isinstance(value, (int, float)):
                            raise ValueError(
                                f"HITL correction for '{key}' expects "
                                f"{type(current).__name__}, got {type(value).__name__}"
                            )
                        fval = float(value)
                        if not math.isfinite(fval):
                            raise ValueError(f"HITL correction for '{key}' must be finite")
                        if key in _CONFIDENCE_FIELDS and not (0.0 <= fval <= 1.0):
                            raise ValueError(f"HITL correction for '{key}' must be in [0.0, 1.0]")
                        value = type(current)(value)
                    elif current is not None and not isinstance(value, type(current)):
                        raise ValueError(
                            f"HITL correction for '{key}' expects "
                            f"{type(current).__name__}, got {type(value).__name__}"
                        )
                    prepared_attrs[key] = value
                else:
                    if str(key) in _FORBIDDEN_METADATA_KEYS:
                        raise ValueError(f"HITL correction cannot overwrite protected metadata key: {key!r}")
                    prepared_meta[str(key)] = value

            for key, value in prepared_attrs.items():
                setattr(node, key, value)
            if prepared_meta:
                if node.metadata is None:
                    node.metadata = {}
                node.metadata.update(prepared_meta)

        # Update task status; only approved human corrections boost confidence.
        if is_rejected:
            task.status = CorrectionStatus.REJECTED_BY_HUMAN
        else:
            node.confidence_score = 1.0
            if "extraction_confidence" not in prepared_attrs and hasattr(node, "extraction_confidence"):
                node.extraction_confidence = 1.0
            if "classification_confidence" not in prepared_attrs and hasattr(node, "classification_confidence"):
                node.classification_confidence = 1.0
            task.status = CorrectionStatus.APPROVED_BY_HUMAN
        task.reviewer_id = reviewer_id

        after_state = {
            "confidence_score": node.confidence_score,
            "metadata": copy.deepcopy(node.metadata) if node.metadata else {},
        }
        for key in correction_payload:
            if key != "rejected" and hasattr(node, key):
                after_state[key] = copy.deepcopy(getattr(node, key))

        from datetime import datetime, timezone
        task.correction_history.append({
            "before": before_state,
            "after": after_state,
            "reviewer_id": reviewer_id,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        })

        output_snapshot = f"Node(id={node.id}, confidence={node.confidence_score}, metadata={node.metadata})"

        # Record provenance step if tracker is provided
        if tracker is not None:
            input_hash = tracker.calculate_content_hash(input_snapshot)
            output_hash = tracker.calculate_content_hash(output_snapshot)

            if tracker.get_lineage(node.id) is None:
                source_loc = SourceLocation(
                    source_uri=doc.source_uri or "unknown_doc",
                    source_sha256=(
                        doc.provenance_info.source_sha256
                        if doc.provenance_info
                        else ""
                    ),
                )
                tracker.register_entity(node.id, source_loc)

            step = TransformationStep(
                agent_type="human",
                agent_id=reviewer_id,
                agent_version="1.0.0",
                input_snapshot_hash=input_hash,
                output_snapshot_hash=output_hash,
                mutation_description=f"Human correction applied by {reviewer_id}",
                confidence_score=1.0,
            )
            tracker.add_transformation_step(node.id, step)

    def get_task(self, task_id: str) -> Optional[HITLTaskItem]:
        """
        Retrieves a task item by ID.
        """
        return self._tasks.get(task_id)

    @staticmethod
    def _get_all_nodes(doc: KnowledgeDocument) -> List[BaseKRMNode]:
        """Every KRM node in the document (RFC 0002 §3), lists/callouts/sidebars
        included — the hand-rolled walk here skipped those, so a low-confidence
        block inside a list was never flagged for review."""
        return [n for n in walk(doc) if isinstance(n, BaseKRMNode)]

    def _find_node_by_id(
        self, doc: KnowledgeDocument, target_id: str
    ) -> Optional[BaseKRMNode]:
        """Finds a node by ID anywhere in the document tree."""
        for n in walk(doc):
            if isinstance(n, BaseKRMNode) and n.id == target_id:
                return n
        return None
