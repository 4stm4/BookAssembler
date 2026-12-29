"""
Pipeline Execution Engine for Knowledge Assembly Engine (KAE).

This module implements PipelineRunner to execute analyzers sequentially with
strict permission enforcement and dependency resolution according to RFC 0005
(docs/architecture/0005-analyzer-api.md).

Guarantees:
- Strict dependency order checking (raises ValueError if dependencies are missing/misordered)
- Runtime security permission enforcement (raises SecurityViolationError)
- Automatic recording of provenance info (analyzer added to applied_analyzers)
- Strict typing (100% mypy --strict compatible)
"""

import copy
import gc
import logging
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Set, Tuple

from src.analyzers.base import (
    BaseAnalyzer,
    KGPermission,
    KRMPermission,
    RGPermission,
    SecurityViolationError,
)
from src.calibration.engine import ConfidenceCalibrator
from src.graph.knowledge_graph import (
    KGEdge,
    KGEntityNode,
    KnowledgeGraph,
    RelationType,
)
from src.graph.reading_graph import (
    ReadingEdge,
    ReadingGraph,
    ReadingTrack,
)
from src.krm.models import (
    BaseKRMNode,
    BlankPageBlock,
    ContainerUnit,
    EphemeraBlock,
    KnowledgeDocument,
    ProvenanceInfo,
    StructuralUnit,
)
from src.krm.traversal import walk as walk_krm

class GuardedReadingGraph(ReadingGraph):
    """
    Proxy wrapper around ReadingGraph that enforces RGPermission checks.
    """

    def __init__(self, target_rg: ReadingGraph, permissions: Set[RGPermission]) -> None:
        super().__init__()
        self._target = target_rg
        self._permissions = permissions

    def add_step(
        self,
        source_id: str,
        target_id: str,
        track: ReadingTrack = ReadingTrack.MAIN_FLOW,
        confidence: float = 1.0,
        analyzer_name: str = "",
    ) -> None:
        if RGPermission.MUTATE_EDGES not in self._permissions:
            raise SecurityViolationError(
                "Analyzer lacks RGPermission.MUTATE_EDGES permission to add_step."
            )
        self._target.add_step(source_id, target_id, track, confidence, analyzer_name)

    def get_outgoing_edges(
        self, node_id: str, track: Optional[ReadingTrack] = None
    ) -> List[ReadingEdge]:
        if RGPermission.READ not in self._permissions:
            raise SecurityViolationError("Analyzer lacks RGPermission.READ permission.")
        return self._target.get_outgoing_edges(node_id, track)

    def get_incoming_edges(
        self, node_id: str, track: Optional[ReadingTrack] = None
    ) -> List[ReadingEdge]:
        if RGPermission.READ not in self._permissions:
            raise SecurityViolationError("Analyzer lacks RGPermission.READ permission.")
        return self._target.get_incoming_edges(node_id, track)

    def get_sequence(
        self, root_id: str, track: ReadingTrack = ReadingTrack.MAIN_FLOW
    ) -> List[str]:
        if RGPermission.READ not in self._permissions:
            raise SecurityViolationError("Analyzer lacks RGPermission.READ permission.")
        return self._target.get_sequence(root_id, track)

    def heads(self, track: ReadingTrack = ReadingTrack.MAIN_FLOW) -> List[str]:
        if RGPermission.READ not in self._permissions:
            raise SecurityViolationError("Analyzer lacks RGPermission.READ permission.")
        return self._target.heads(track)

    def validate_invariants(
        self,
        container_members: Dict[str, Set[str]],
        live_block_ids: Set[str],
    ) -> List[str]:
        if RGPermission.READ not in self._permissions:
            raise SecurityViolationError("Analyzer lacks RGPermission.READ permission.")
        return self._target.validate_invariants(container_members, live_block_ids)

    def to_json_dict(self) -> Dict[str, Any]:
        if RGPermission.READ not in self._permissions:
            raise SecurityViolationError("Analyzer lacks RGPermission.READ permission.")
        return self._target.to_json_dict()

class GuardedKnowledgeGraph(KnowledgeGraph):
    """
    Proxy wrapper around KnowledgeGraph that enforces KGPermission checks.
    """

    def __init__(self, target_kg: KnowledgeGraph, permissions: Set[KGPermission]) -> None:
        super().__init__()
        self._target = target_kg
        self._permissions = permissions

    def add_entity(self, entity: KGEntityNode) -> None:
        if KGPermission.MUTATE_ENTITIES not in self._permissions:
            raise SecurityViolationError(
                "Analyzer lacks KGPermission.MUTATE_ENTITIES permission to add_entity."
            )
        self._target.add_entity(entity)

    def get_entity(self, entity_id: str) -> Optional[KGEntityNode]:
        if KGPermission.READ not in self._permissions:
            raise SecurityViolationError("Analyzer lacks KGPermission.READ permission.")
        return self._target.get_entity(entity_id)

    def iter_entities(self) -> List[KGEntityNode]:
        if KGPermission.READ not in self._permissions:
            raise SecurityViolationError("Analyzer lacks KGPermission.READ permission.")
        return self._target.iter_entities()

    def add_edge(
        self,
        source_id: str,
        target_id: str,
        relation_type: RelationType,
        confidence: float = 1.0,
        analyzer_name: str = "",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        if KGPermission.MUTATE_EDGES not in self._permissions:
            raise SecurityViolationError(
                "Analyzer lacks KGPermission.MUTATE_EDGES permission to add_edge."
            )
        self._target.add_edge(
            source_id, target_id, relation_type, confidence, analyzer_name, metadata
        )

    def get_outgoing_edges(
        self, node_id: str, relation_type: Optional[RelationType] = None
    ) -> List[KGEdge]:
        if KGPermission.READ not in self._permissions:
            raise SecurityViolationError("Analyzer lacks KGPermission.READ permission.")
        return self._target.get_outgoing_edges(node_id, relation_type)

    def get_incoming_edges(
        self, node_id: str, relation_type: Optional[RelationType] = None
    ) -> List[KGEdge]:
        if KGPermission.READ not in self._permissions:
            raise SecurityViolationError("Analyzer lacks KGPermission.READ permission.")
        return self._target.get_incoming_edges(node_id, relation_type)

    def validate_integrity(self, krm_node_ids: Set[str]) -> List[str]:
        if KGPermission.READ not in self._permissions:
            raise SecurityViolationError("Analyzer lacks KGPermission.READ permission.")
        return self._target.validate_integrity(krm_node_ids)

    def to_json_dict(self) -> Dict[str, Any]:
        if KGPermission.READ not in self._permissions:
            raise SecurityViolationError("Analyzer lacks KGPermission.READ permission.")
        return self._target.to_json_dict()

class GuardedKnowledgeDocument(KnowledgeDocument):
    """
    Proxy wrapper around KnowledgeDocument that enforces KRMPermission checks.
    """

    def __init__(
        self, target_doc: KnowledgeDocument, permissions: Set[KRMPermission]
    ) -> None:
        object.__setattr__(self, "_target", target_doc)
        object.__setattr__(self, "_permissions", permissions)
        object.__setattr__(self, "_initializing", True)
        super().__init__(
            id=target_doc.id,
            visual_layout=target_doc.visual_layout,
            confidence_score=target_doc.confidence_score,
            is_tombstoned=target_doc.is_tombstoned,
            metadata=target_doc.metadata,
            provenance_info=target_doc.provenance_info,
            title=target_doc.title,
            source_uri=target_doc.source_uri,
            source_type=target_doc.source_type,
            root_containers=target_doc.root_containers,
        )
        object.__setattr__(self, "_initializing", False)

    def __getattribute__(self, name: str) -> Any:
        if name in ("_target", "_permissions", "_initializing"):
            return object.__getattribute__(self, name)

        if object.__getattribute__(self, "_initializing"):
            return object.__getattribute__(self, name)

        try:
            permissions = object.__getattribute__(self, "_permissions")
            target = object.__getattribute__(self, "_target")
        except AttributeError:
            return object.__getattribute__(self, name)

        if KRMPermission.READ not in permissions:
            raise SecurityViolationError(
                f"Analyzer lacks KRMPermission.READ permission to access '{name}'."
            )

        return getattr(target, name)

    def __setattr__(self, name: str, value: Any) -> None:
        if name in ("_target", "_permissions", "_initializing"):
            object.__setattr__(self, name, value)
            return

        if getattr(self, "_initializing", False):
            object.__setattr__(self, name, value)
            return

        try:
            permissions = object.__getattribute__(self, "_permissions")
            target = object.__getattribute__(self, "_target")
        except AttributeError:
            object.__setattr__(self, name, value)
            return

        if name == "is_tombstoned":
            current_tomb = bool(getattr(target, "is_tombstoned", False))
            new_tomb = bool(value)
            if new_tomb and not current_tomb:
                if KRMPermission.TOMBSTONE not in permissions:
                    raise SecurityViolationError(
                        "Analyzer lacks KRMPermission.TOMBSTONE permission to tombstone node."
                    )
            elif current_tomb and not new_tomb:
                raise SecurityViolationError(
                    "Analyzer cannot un-tombstone document node (RFC 0001 §2.4)."
                )
            elif KRMPermission.MUTATE_ATTRIBUTES not in permissions and KRMPermission.TOMBSTONE not in permissions:
                raise SecurityViolationError(
                    "Analyzer lacks permission to modify 'is_tombstoned'."
                )
            value = new_tomb
        else:
            if KRMPermission.MUTATE_ATTRIBUTES not in permissions:
                raise SecurityViolationError(
                    f"Analyzer lacks KRMPermission.MUTATE_ATTRIBUTES permission to set '{name}'."
                )

        setattr(target, name, value)
        object.__setattr__(self, name, value)

class PipelineRunner:
    """
    Pipeline Engine responsible for validating dependency order, enforcing permissions,
    and running analyzers sequentially while updating provenance tracking.
    """

    def __init__(self, analyzers: List[BaseAnalyzer]) -> None:
        self._validate_dependencies(analyzers)
        self._analyzers = list(analyzers)
        self._calibrator = ConfidenceCalibrator()
        # The analyzers the last execute() rolled back, by name, each with
        # its error ("ValueError: ..."). Rolling one back keeps the document
        # whole, but its work is missing from it, and a log line alone let
        # such a failure go unseen: the table analyzer failed on a scanned
        # spec page from 2 October to 23 October, every table of the page
        # lost, and nothing was red.
        self.failures: List[Tuple[str, str]] = []

    def _validate_dependencies(self, analyzers: List[BaseAnalyzer]) -> None:
        """
        Validates that all depends_on requirements are satisfied in preceding analyzer order.
        Raises ValueError if a dependency is missing or ordered after the dependent analyzer.
        """
        registered_names: Set[str] = set()

        for analyzer in analyzers:
            name = analyzer.manifest.name
            for dep in analyzer.manifest.depends_on:
                if dep not in registered_names:
                    raise ValueError(
                        f"Pipeline configuration error: Analyzer '{name}' depends on '{dep}', "
                        f"but '{dep}' is missing or placed after '{name}' in the pipeline."
                    )
            registered_names.add(name)

    @staticmethod
    def _krm_signatures(doc: KnowledgeDocument) -> Dict[str, tuple]:
        """id -> (class name, is_tombstoned) for every structural KRM node —
        containers and blocks. Inlines / spans / table cells are sub-parts of a
        block and legitimately change shape when their block is transformed, so
        they are not tracked here (RFC 0002 §inv4 already protects span text)."""
        return {
            n.id: (type(n).__name__, bool(n.is_tombstoned))
            for n in walk_krm(doc)
            if isinstance(n, (KnowledgeDocument, ContainerUnit, StructuralUnit))
        }

    def _verify_krm_permissions(
        self, before: Dict[str, tuple], after: Dict[str, tuple], manifest: Any
    ) -> None:
        """Compare the KRM tree before/after an analyzer and reject structural
        changes the manifest did not declare.

        The Guarded* proxies only intercept attribute writes on the document
        root — analyzers mutate child nodes directly, so the permission matrix
        (RFC 0005 §2, §5) was effectively unenforced. This post-hoc check runs
        against the deepcopy snapshot the pipeline already takes for rollback.
        """
        perms = manifest.krm_permissions
        # A block vanishing is a silent deletion (RFC 0001 §2.4) unless the
        # analyzer may TRANSFORM_NODE — a transform legitimately consumes a
        # block into another structure (a paragraph merged into a table cell).
        removed = before.keys() - after.keys()
        if removed and KRMPermission.TRANSFORM_NODE not in perms:
            raise SecurityViolationError(
                f"Analyzer '{manifest.name}' removed {len(removed)} block(s) from "
                f"the KRM tree; blocks may only be tombstoned (RFC 0001 §2.4)."
            )
        added = after.keys() - before.keys()
        if added and KRMPermission.INSERT not in perms:
            raise SecurityViolationError(
                f"Analyzer '{manifest.name}' inserted {len(added)} block(s) "
                f"without KRMPermission.INSERT."
            )
        for nid in after.keys() & before.keys():
            (b_type, b_tomb), (a_type, a_tomb) = before[nid], after[nid]
            if a_type != b_type and KRMPermission.TRANSFORM_NODE not in perms:
                raise SecurityViolationError(
                    f"Analyzer '{manifest.name}' changed node {nid} "
                    f"{b_type} -> {a_type} without KRMPermission.TRANSFORM_NODE."
                )
            if a_tomb and not b_tomb and KRMPermission.TOMBSTONE not in perms:
                raise SecurityViolationError(
                    f"Analyzer '{manifest.name}' tombstoned node {nid} "
                    f"without KRMPermission.TOMBSTONE."
                )
            if b_tomb and not a_tomb:
                raise SecurityViolationError(
                    f"Analyzer '{manifest.name}' un-tombstoned node {nid} "
                    f"(RFC 0001 §2.4)."
                )

    def _record_provenance(self, doc: KnowledgeDocument, analyzer_name: str) -> None:
        """Record `analyzer_name` on every KRM node's applied_analyzers
        (RFC 0011). One shared walk — the hand-rolled recursion here skipped
        SidebarBlock and IndexEntryBlock subtrees.
        """
        utc_now = datetime.now(timezone.utc).isoformat()
        for node in walk_krm(doc):
            if not isinstance(node, BaseKRMNode):
                continue
            if node.provenance_info is None:
                node.provenance_info = ProvenanceInfo(
                    adapter_name="PipelineRunner",
                    extraction_timestamp_utc=utc_now,
                    applied_analyzers=[analyzer_name],
                )
            elif analyzer_name not in node.provenance_info.applied_analyzers:
                node.provenance_info.applied_analyzers.append(analyzer_name)

    def _calibrate_confidences(self, doc: KnowledgeDocument, category: str) -> None:
        """Rescale raw confidences to empirical accuracy (RFC 0017 §3).

        A node is calibrated once — the marker keeps a later analyzer in the same
        run from rescaling an already-calibrated score, and preserves the raw
        value so the mapping stays auditable.
        """
        for node in walk_krm(doc):
            if not isinstance(node, BaseKRMNode):
                continue
            marker = (node.metadata or {}).get("calibration")
            if marker:
                continue

            raw = node.confidence_score
            calibrated = self._calibrator.calibrate_score(raw, category)
            if calibrated != raw:
                node.confidence_score = calibrated
            node.metadata = node.metadata or {}
            node.metadata["calibration"] = {
                "category": category,
                "raw_confidence": raw,
            }

    def execute(
        self,
        doc: KnowledgeDocument,
        rg: ReadingGraph,
        kg: KnowledgeGraph,
        context: Optional[Dict[str, Any]] = None,
        on_progress: Optional[Any] = None,
    ) -> None:
        """
        Executes all analyzers in sequence with permission guards and records provenance.
        on_progress: optional callback(step: int, total: int, analyzer_name: str)
        """
        total = len(self._analyzers)
        self.failures = []
        for step, analyzer in enumerate(self._analyzers):
            manifest = analyzer.manifest

            if on_progress:
                on_progress(step, total, manifest.name)
                step_context = dict(context) if context is not None else {}
                step_context["on_subprogress"] = (
                    lambda detail, _s=step, _t=total, _n=manifest.name: on_progress(
                        _s, _t, f"{_n}: {detail}"
                    )
                )
            else:
                step_context = context

            # RFC 0005 §6.1 Failure Isolation: snapshot doc/rg/kg before the run so
            # a crashing analyzer is rolled back and the pipeline continues from the
            # pre-run state instead of leaving a half-mutated document.
            doc_snap = copy.deepcopy(doc)
            rg_snap = copy.deepcopy(rg)
            kg_snap = copy.deepcopy(kg)
            krm_before = self._krm_signatures(doc)

            guarded_doc = GuardedKnowledgeDocument(doc, manifest.krm_permissions)
            guarded_rg = GuardedReadingGraph(rg, manifest.rg_permissions)
            guarded_kg = GuardedKnowledgeGraph(kg, manifest.kg_permissions)

            try:
                analyzer.run(guarded_doc, guarded_rg, guarded_kg, step_context)
                self._verify_krm_permissions(
                    krm_before, self._krm_signatures(doc), manifest
                )
            except SecurityViolationError:
                self._restore_state(doc, doc_snap)
                self._restore_state(rg, rg_snap)
                self._restore_state(kg, kg_snap)
                del doc_snap, rg_snap, kg_snap
                raise
            except Exception as exc:
                logging.getLogger(__name__).exception(
                    "Analyzer '%s' failed; rolling back to pre-run state (RFC 0005 §6.1)",
                    manifest.name,
                )
                self.failures.append((manifest.name, f"{type(exc).__name__}: {exc}"))
                self._restore_state(doc, doc_snap)
                self._restore_state(rg, rg_snap)
                self._restore_state(kg, kg_snap)
                del doc_snap, rg_snap, kg_snap
                if len(krm_before) > 1000:
                    gc.collect()
                continue

            del doc_snap, rg_snap, kg_snap
            if len(krm_before) > 1000:
                gc.collect()

            if manifest.calibration_category:
                self._calibrate_confidences(doc, manifest.calibration_category)

            # Upon successful run, log analyzer in provenance info across KRM nodes
            if KRMPermission.READ in manifest.krm_permissions:
                self._record_provenance(doc, manifest.name)

        # RFC 0003 §5.1: verify no dangling KG edges after the pipeline completes.
        krm_ids = self._collect_krm_ids(doc)
        violations = kg.validate_integrity(krm_ids)
        if violations:
            logging.getLogger(__name__).warning(
                "KG integrity: %d dangling edge endpoint(s): %s",
                len(violations), "; ".join(violations[:10]),
            )

        # RFC 0004 §5.2/§5.3: Single Head per Track and No Isolation.
        rg_violations = rg.validate_invariants(
            self._container_members(doc), self._live_block_ids(doc)
        )
        if rg_violations:
            logging.getLogger(__name__).warning(
                "RG invariants: %d violation(s): %s",
                len(rg_violations), "; ".join(rg_violations[:10]),
            )

        if on_progress:
            on_progress(total, total, "done")

    def _container_members(self, doc: KnowledgeDocument) -> Dict[str, Set[str]]:
        """Live blocks each container holds directly (RFC 0004 §5.2).

        Blocks nested inside another block (a paragraph in a table cell, a list
        item) are not members: the reading order sequences container-level
        blocks, and their parent carries what is inside them.
        """
        members: Dict[str, Set[str]] = {}
        for node in walk_krm(doc):
            if not isinstance(node, ContainerUnit):
                continue
            own = {
                child.id
                for child in node.children
                if isinstance(child, StructuralUnit)
                and not isinstance(child, (EphemeraBlock, BlankPageBlock))
                and not child.is_tombstoned
            }
            if own:
                members[node.id] = own
        return members

    def _live_block_ids(self, doc: KnowledgeDocument) -> Set[str]:
        """Blocks a reading track must cover (RFC 0004 §5.3).

        Only blocks a container holds directly: content nested inside a table
        cell or a list item is carried by that parent block, which is itself
        sequenced, so requiring a separate edge for it would flag every
        well-formed document.
        """
        live: Set[str] = set()
        for members in self._container_members(doc).values():
            live |= members
        return live

    def _collect_krm_ids(self, doc: KnowledgeDocument) -> Set[str]:
        # One shared walk (src/krm/traversal): the hand-rolled version here
        # skipped SidebarBlock bodies, so edges into a sidebar read as dangling
        # (RFC 0003 §5.1) even when the target existed.
        return {
            n.id for n in walk_krm(doc)
            if isinstance(n, BaseKRMNode)
        }

    @staticmethod
    def _restore_state(target: Any, snapshot: Any) -> None:
        """Restore a live object in place from a deep-copied snapshot (rollback)."""
        target.__dict__.clear()
        target.__dict__.update(snapshot.__dict__)
