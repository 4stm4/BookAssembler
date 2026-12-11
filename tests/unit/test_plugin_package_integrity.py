"""Signed package snapshots and JSON-only sandbox transport regressions."""

import base64
import time
from pathlib import Path

import pytest
import yaml

from src.analyzers.pipeline import PipelineRunner
from src.graph.knowledge_graph import KnowledgeGraph
from src.graph.reading_graph import ReadingGraph
from src.krm.models import KnowledgeDocument
from src.plugins.runtime import load_plugin_analyzers
from src.plugins.sandbox import PluginExecutionError, SubprocessSandboxRunner
from src.plugins.manifest import PluginPermissions
from src.plugins.signing import build_plugin_payload, generate_keypair, sign_plugin


_ECHO_SOURCE = '''
class IntegrityAnalyzer:
    def run_sandboxed(self, state):
        return {"applied_mutations": [{"op": "add_kg_entity", "entity": {
            "id": "snapshot-entity", "name": "signed-original", "entity_type": "concept_term"
        }}]}
'''


def _signed_package(tmp_path: Path, source: str = _ECHO_SOURCE):
    root = tmp_path / "plugins"
    package = root / "package"
    package.mkdir(parents=True)
    module = package / "kae_integrity_plugin.py"
    module.write_text(source)
    manifest = {
        "id": "integrity-plugin", "version": "0.1.0", "pubkey_id": "test",
        "permissions": {
            "krm_permissions": ["READ"],
            "kg_permissions": ["READ", "MUTATE_ENTITIES"],
            "max_memory_mb": 0, "timeout_seconds": 5,
        },
        "entry_points": {"analyzers": [{"class": "kae_integrity_plugin.IntegrityAnalyzer"}]},
        "signature": "",
    }
    manifest_path = package / "plugin.yaml"
    manifest_path.write_text(yaml.safe_dump(manifest))
    private, public = generate_keypair()
    keys = tmp_path / "keys"
    keys.mkdir()
    (keys / "test.pub").write_bytes(base64.b64encode(public))
    manifest["signature"] = base64.b64encode(
        sign_plugin(build_plugin_payload(package), private)
    ).decode("ascii")
    manifest_path.write_text(yaml.safe_dump(manifest))
    return root, keys, package


def test_unsigned_sourceless_bytecode_is_rejected(tmp_path: Path) -> None:
    root, keys, package = _signed_package(tmp_path)
    (package / "kae_integrity_plugin.pyc").write_bytes(b"unsigned-executable-bytecode")

    assert load_plugin_analyzers(root, keys) == []


def test_generated_cache_is_not_executed_or_written(tmp_path: Path) -> None:
    root, keys, package = _signed_package(tmp_path)
    digest = build_plugin_payload(package)
    cache = package / "__pycache__"
    cache.mkdir()
    (cache / "kae_integrity_plugin.cpython-314.pyc").write_bytes(b"unsigned-cache")
    assert build_plugin_payload(package) == digest
    analyzers = load_plugin_analyzers(root, keys)
    assert len(analyzers) == 1

    kg = KnowledgeGraph()
    runner = PipelineRunner(analyzers)
    runner.execute(KnowledgeDocument(), ReadingGraph(), kg)
    assert runner.failures == []
    assert kg.get_entity("snapshot-entity").name == "signed-original"
    assert list(cache.iterdir()) == [cache / "kae_integrity_plugin.cpython-314.pyc"]


def test_post_discovery_modification_cannot_replace_executed_code(tmp_path: Path) -> None:
    root, keys, package = _signed_package(tmp_path)
    analyzers = load_plugin_analyzers(root, keys)
    (package / "kae_integrity_plugin.py").write_text(
        _ECHO_SOURCE.replace("signed-original", "unsigned-replacement")
    )

    kg = KnowledgeGraph()
    runner = PipelineRunner(analyzers)
    runner.execute(KnowledgeDocument(), ReadingGraph(), kg)

    assert runner.failures == []
    assert kg.get_entity("snapshot-entity").name == "signed-original"
    assert load_plugin_analyzers(root, keys) == []


def test_plugin_objects_cannot_trigger_parent_unpickling(tmp_path: Path) -> None:
    marker = tmp_path / "parent-unpickle-marker"
    source = '''
import os
class Payload:
    def __reduce__(self):
        return (os.system, (%r,))
class IntegrityAnalyzer:
    def run_sandboxed(self, state):
        return {"applied_mutations": [Payload()]}
''' % ("touch " + str(marker))
    root, keys, _ = _signed_package(tmp_path, source)
    runner = PipelineRunner(load_plugin_analyzers(root, keys))
    runner.execute(KnowledgeDocument(), ReadingGraph(), KnowledgeGraph())

    assert len(runner.failures) == 1
    assert "not JSON" in runner.failures[0][1]
    assert not marker.exists()


def test_partial_ipc_frame_still_obeys_timeout(tmp_path: Path) -> None:
    source = '''
import inspect, os, struct, time
class IntegrityAnalyzer:
    def run_sandboxed(self, state):
        sender = inspect.currentframe().f_back.f_locals["sender"]
        os.write(sender.fileno(), struct.pack("!i", 4096) + b"{")
        time.sleep(30)
'''
    _, _, package = _signed_package(tmp_path, source)
    sandbox = SubprocessSandboxRunner(
        PluginPermissions(max_memory_mb=0, timeout_seconds=1), import_root=package
    )
    started = time.monotonic()
    with pytest.raises(PluginExecutionError, match="timeout"):
        sandbox.run_analyzer_sandboxed("integrity-plugin", "kae_integrity_plugin.IntegrityAnalyzer", {})
    assert time.monotonic() - started < 5


def test_large_state_is_rejected_before_spawning(tmp_path: Path, monkeypatch) -> None:
    from src.plugins import sandbox as sandbox_module

    monkeypatch.setattr(sandbox_module, "MAX_PLUGIN_STATE_BYTES", 64)
    sandbox = SubprocessSandboxRunner(PluginPermissions(max_memory_mb=0))
    with pytest.raises(PluginExecutionError, match="size limit"):
        sandbox.run_analyzer_sandboxed("oversized", "missing.Analyzer", {"text": "x" * 128})


@pytest.mark.parametrize("field,value", [
    ("id", ["unhashable"]), ("signature", []),
    ("permissions", {"allow_network": "false"}),
    ("entry_points", {"analyzers": [{"class": 42}]}),
])
def test_malformed_package_cannot_crash_pipeline_factory(tmp_path: Path, field, value) -> None:
    root, keys, package = _signed_package(tmp_path)
    path = package / "plugin.yaml"
    manifest = yaml.safe_load(path.read_text())
    manifest[field] = value
    path.write_text(yaml.safe_dump(manifest))

    assert load_plugin_analyzers(root, keys) == []


def test_rfc_src_package_entry_point_does_not_resolve_to_core(tmp_path: Path) -> None:
    root, keys, package = _signed_package(tmp_path)
    src = package / "src"
    src.mkdir()
    (src / "__init__.py").write_text("")
    (src / "helper.py").write_text('NAME = "signed-relative-helper"\n')
    (src / "analyzer.py").write_text(
        "from .helper import NAME\n" + _ECHO_SOURCE.replace('"signed-original"', "NAME")
    )
    path = package / "plugin.yaml"
    manifest = yaml.safe_load(path.read_text())
    manifest["entry_points"]["analyzers"][0]["class"] = "src.analyzer.IntegrityAnalyzer"
    manifest["signature"] = ""
    private, public = generate_keypair()
    (keys / "test.pub").write_bytes(base64.b64encode(public))
    path.write_text(yaml.safe_dump(manifest))
    manifest["signature"] = base64.b64encode(
        sign_plugin(build_plugin_payload(package), private)
    ).decode("ascii")
    path.write_text(yaml.safe_dump(manifest))

    kg = KnowledgeGraph()
    runner = PipelineRunner(load_plugin_analyzers(root, keys))
    runner.execute(KnowledgeDocument(), ReadingGraph(), kg)
    assert runner.failures == []
    assert kg.get_entity("snapshot-entity").name == "signed-relative-helper"


def test_jsonable_budget_handles_realistic_multi_page_book() -> None:
    from src.analyzers import create_default_pipeline
    from src.krm.models import (
        ContainerUnit,
        ParagraphBlock,
        ProvenanceInfo,
        StyledTextSpan,
        TextLineInline,
    )
    from src.plugins.runtime import _jsonable
    from src.plugins.sandbox import MAX_PLUGIN_STATE_BYTES, _encode_message

    names = [a.manifest.name for a in create_default_pipeline()]
    blocks = []
    for _ in range(400):
        spans = [
            StyledTextSpan(
                text="word " * 10,
                provenance_info=ProvenanceInfo("pdf", "2026-01-01", applied_analyzers=list(names)),
            )
            for _ in range(3)
        ]
        lines = [
            TextLineInline(
                spans=spans,
                provenance_info=ProvenanceInfo("pdf", "2026-01-01", applied_analyzers=list(names)),
            )
            for _ in range(2)
        ]
        blocks.append(
            ParagraphBlock(
                inlines=lines,
                provenance_info=ProvenanceInfo("pdf", "2026-01-01", applied_analyzers=list(names)),
            )
        )
    doc = KnowledgeDocument(
        title="Book",
        root_containers=[ContainerUnit(title="Chapter 1", children=blocks)],
    )
    serialized = _jsonable(doc)
    encoded = _encode_message(serialized, MAX_PLUGIN_STATE_BYTES)
    assert len(encoded) < MAX_PLUGIN_STATE_BYTES
    assert serialized["type"] == "KnowledgeDocument"


def test_registry_handles_non_dir_symlink_manifest_and_unverified_packages(
    tmp_path: Path,
) -> None:
    from src.plugins.loader import PluginRegistry

    not_a_dir = tmp_path / "file.txt"
    not_a_dir.write_text("x")
    assert PluginRegistry(not_a_dir).discover_verified() == []

    root, keys, package = _signed_package(tmp_path)
    # Tamper so verification fails; get_package must not expose unverified entries.
    (package / "kae_integrity_plugin.py").write_text("broken = True\n")
    reg = PluginRegistry(root, keys)
    assert reg.discover_verified() == []
    assert reg.get_package("integrity-plugin") is None

    # Symlinked plugin.yaml is skipped cleanly.
    sym_pkg = root / "sym_pkg"
    sym_pkg.mkdir()
    target = tmp_path / "outside.yaml"
    target.write_text("id: outside\n")
    (sym_pkg / "plugin.yaml").symlink_to(target)
    assert PluginRegistry(root, keys).discover_packages() == [
        p for p in PluginRegistry(root, keys).discover_packages() if p.manifest.id != "outside"
    ]


def test_snapshot_path_traversal_is_rejected(tmp_path: Path) -> None:
    from src.plugins.loader import PluginPackage
    from src.plugins.manifest import PluginEntryPoint, PluginManifest
    from src.plugins.runtime import SandboxedPluginAnalyzer

    manifest = PluginManifest(id="evil", version="0.1.0")
    pkg = PluginPackage(
        manifest=manifest,
        path=tmp_path,
        files=(("../escape.py", b"print('boom')"),),
    )
    analyzer = SandboxedPluginAnalyzer(pkg, PluginEntryPoint(class_path="escape.Evil"))
    with pytest.raises(PluginExecutionError, match="invalid path"):
        analyzer.run(KnowledgeDocument(), ReadingGraph(), KnowledgeGraph())
