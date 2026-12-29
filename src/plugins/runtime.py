"""Runtime bridge from verified plugin packages to the analyzer pipeline.

The bridge itself is trusted core code.  It never imports a plugin module in
the API process: the dotted entry point is resolved only by the sandbox child,
which returns a permission-checked Mutation Delta.
"""

import base64
import copy
import logging
import threading
from dataclasses import fields, is_dataclass
from enum import Enum
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Dict, List, Optional, Union

from src.analyzers.base import AnalyzerManifest, BaseAnalyzer
from src.graph.knowledge_graph import KnowledgeGraph
from src.graph.reading_graph import ReadingGraph
from src.krm.models import BaseKRMNode, InlineUnit, KnowledgeDocument, SpanUnit
from src.plugins.api import _KG_PERM_MAP, _KRM_PERM_MAP, _RG_PERM_MAP
from src.plugins.loader import PluginPackage, PluginRegistry
from src.plugins.manifest import PluginEntryPoint, PluginManifest
from src.plugins.mutations import MutationDelta
from src.plugins.sandbox import (
    MAX_PLUGIN_STATE_BYTES,
    PluginExecutionError,
    SubprocessSandboxRunner,
)

log = logging.getLogger(__name__)
_EXECUTION_SLOT = threading.BoundedSemaphore(1)


class SandboxedPluginAnalyzer(BaseAnalyzer):
    """Core analyzer adapter that delegates one plugin entry point to a child."""

    def __init__(self, package: PluginPackage, entry_point: PluginEntryPoint) -> None:
        self._package = package
        self._plugin_manifest = copy.deepcopy(package.manifest)
        self._entry_point = copy.deepcopy(entry_point)
        permissions = package.manifest.permissions
        super().__init__(
            AnalyzerManifest(
                name=f"plugin:{package.manifest.id}:{entry_point.class_path}",
                version=package.manifest.version,
                description=(
                    f"Sandboxed plugin analyzer from "
                    f"{package.manifest.name or package.manifest.id}"
                ),
                krm_permissions={
                    _KRM_PERM_MAP[name]
                    for name in permissions.krm_permissions
                    if name in _KRM_PERM_MAP
                },
                rg_permissions={
                    _RG_PERM_MAP[name]
                    for name in permissions.rg_permissions
                    if name in _RG_PERM_MAP
                },
                kg_permissions={
                    _KG_PERM_MAP[name]
                    for name in permissions.kg_permissions
                    if name in _KG_PERM_MAP
                },
            )
        )

    def run(
        self,
        doc: KnowledgeDocument,
        rg: ReadingGraph,
        kg: KnowledgeGraph,
        context: Optional[Dict[str, Any]] = None,
    ) -> None:
        # A 3-GiB edge engine must not serialize and spawn one full state copy
        # for every concurrently imported book at the same time.
        with _EXECUTION_SLOT:
            self._run(doc, rg, kg, context)

    def _run(
        self,
        doc: KnowledgeDocument,
        rg: ReadingGraph,
        kg: KnowledgeGraph,
        context: Optional[Dict[str, Any]],
    ) -> None:
        permissions = self._plugin_manifest.permissions
        budget = [MAX_PLUGIN_STATE_BYTES]
        doc_state: Dict[str, Any] = {
            "document": (
                _jsonable(doc, budget) if "READ" in permissions.krm_permissions else None
            ),
            "reading_graph": (
                _jsonable(rg.to_json_dict(), budget)
                if "READ" in permissions.rg_permissions else None
            ),
            "knowledge_graph": (
                _jsonable(kg.to_json_dict(), budget)
                if "READ" in permissions.kg_permissions else None
            ),
            "context": _jsonable(context or {}, budget),
        }
        if not self._package.files:
            raise PluginExecutionError("Plugin has no verified package snapshot")
        # Only the bytes authenticated during discovery are materialized. The
        # original directory may be changed or removed while a book is running;
        # neither change can replace the code executed for this pipeline.
        with TemporaryDirectory(prefix="kae-plugin-") as temporary:
            import_root = Path(temporary)
            resolved_root = import_root.resolve()
            for relative, raw in self._package.files:
                destination = (import_root / relative).resolve()
                if (
                    not destination.is_relative_to(resolved_root)
                    or destination == resolved_root
                ):
                    raise PluginExecutionError(
                        f"Plugin package contains invalid path: {relative!r}"
                    )
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_bytes(raw)
            sandbox = SubprocessSandboxRunner(permissions, import_root=import_root)
            raw_delta = sandbox.run_analyzer_sandboxed(
                plugin_id=self._plugin_manifest.id,
                analyzer_class=self._entry_point.class_path,
                doc_state=doc_state,
                timeout_sec=permissions.timeout_seconds,
            )
        delta = MutationDelta.from_dict(raw_delta)
        applied = delta.apply(doc, rg, kg, permissions)
        log.info(
            "Plugin %s entry point %s applied %d mutation(s)",
            self._plugin_manifest.id,
            self._entry_point.class_path,
            applied,
        )


def load_plugin_analyzers(
    plugins_dir: Union[str, Path],
    trusted_keys_dir: Optional[Union[str, Path]] = None,
    target_recipe: str = "default",
) -> List[BaseAnalyzer]:
    """Discover verified packages and wrap matching analyzer entry points."""
    root = Path(plugins_dir)
    keys = Path(trusted_keys_dir) if trusted_keys_dir else None
    registry = PluginRegistry(root, keys)
    analyzers: List[BaseAnalyzer] = []
    for package in registry.discover_verified():
        for entry_point in _analyzer_entry_points(package.manifest):
            if not _matches_recipe(entry_point, target_recipe):
                continue
            if not entry_point.class_path or "." not in entry_point.class_path:
                log.warning(
                    "Plugin %s has an invalid analyzer entry point %r",
                    package.manifest.id,
                    entry_point.class_path,
                )
                continue
            analyzers.append(SandboxedPluginAnalyzer(package, entry_point))
    return analyzers


def _analyzer_entry_points(manifest: PluginManifest) -> List[PluginEntryPoint]:
    # ``analyzers`` is the RFC 0010 spelling.  Accept the short-lived singular
    # feature-branch spelling as a compatibility bridge for existing packages.
    return list(manifest.entry_points.get("analyzers", [])) + list(
        manifest.entry_points.get("analyzer", [])
    )


def _matches_recipe(entry_point: PluginEntryPoint, target_recipe: str) -> bool:
    declared = entry_point.target_recipe.strip()
    if not declared or declared == "*":
        return True
    target = target_recipe.strip()
    return declared.removeprefix("recipe.") == target.removeprefix("recipe.")


def _jsonable(
    value: Any,
    budget: Optional[List[int]] = None,
    seen: Optional[set[int]] = None,
) -> Any:
    """Turn dataclass state into data only; no live core objects cross IPC."""
    if budget is None:
        budget = [MAX_PLUGIN_STATE_BYTES]
    if seen is None:
        seen = set()
    # Bound traversal before making copies using an estimate close to JSON size;
    # _encode_message still enforces the exact UTF-8 byte cap before spawning.
    if value is None or isinstance(value, bool):
        cost = 5
    elif isinstance(value, (int, float)):
        cost = 12
    elif isinstance(value, str):
        cost = len(value) + 4
    elif isinstance(value, bytes):
        cost = (len(value) * 4) // 3 + 16
    else:
        cost = 16
    budget[0] -= cost
    if budget[0] < 0:
        raise PluginExecutionError("Plugin state exceeds its size limit")
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, bytes):
        return {"base64": base64.b64encode(value).decode("ascii")}
    if isinstance(value, Enum):
        return _jsonable(value.value, budget, seen)
    if is_dataclass(value) and not isinstance(value, type):
        obj_id = id(value)
        if obj_id in seen:
            raise PluginExecutionError("Plugin state contains a reference cycle")
        seen.add(obj_id)
        try:
            # PipelineRunner records all 35+ analyzer names on every span and inline.
            # Document/container/block nodes keep full provenance; eliding it on
            # leaf inlines/spans keeps real multi-hundred-page books within the cap.
            omit_provenance = isinstance(value, (InlineUnit, SpanUnit))
            result: Dict[str, Any] = {}
            for field in fields(value):
                budget[0] -= len(field.name) + 4
                if budget[0] < 0:
                    raise PluginExecutionError("Plugin state exceeds its size limit")
                if omit_provenance and field.name == "provenance_info":
                    result[field.name] = None
                else:
                    result[field.name] = _jsonable(getattr(value, field.name), budget, seen)
            if isinstance(value, BaseKRMNode):
                node_type = type(value).__name__
                if node_type == "GuardedKnowledgeDocument":
                    node_type = "KnowledgeDocument"
                result["type"] = node_type
            return result
        finally:
            seen.discard(obj_id)
    if isinstance(value, dict):
        obj_id = id(value)
        if obj_id in seen:
            raise PluginExecutionError("Plugin state contains a reference cycle")
        seen.add(obj_id)
        try:
            result_dict: Dict[str, Any] = {}
            for key, item in value.items():
                key_str = str(key)
                budget[0] -= len(key_str) + 4
                if budget[0] < 0:
                    raise PluginExecutionError("Plugin state exceeds its size limit")
                result_dict[key_str] = _jsonable(item, budget, seen)
            return result_dict
        finally:
            seen.discard(obj_id)
    if isinstance(value, (list, tuple, set)):
        obj_id = id(value)
        if obj_id in seen:
            raise PluginExecutionError("Plugin state contains a reference cycle")
        seen.add(obj_id)
        try:
            return [_jsonable(item, budget, seen) for item in value]
        finally:
            seen.discard(obj_id)
    if isinstance(value, Path):
        return str(value)
    text = repr(value)
    if len(text) > budget[0]:
        raise PluginExecutionError("Plugin state exceeds its size limit")
    budget[0] -= len(text)
    return text
