"""Runtime integration for signed, sandboxed analyzer plugins (RFC 0010)."""

import base64
import json
import shutil
import sys
from pathlib import Path

import pytest
import yaml

from src.analyzers import create_configured_pipeline
from src.analyzers.base import AnalyzerManifest, BaseAnalyzer, KGPermission
from src.analyzers.pipeline import PipelineRunner
from src.graph.knowledge_graph import KGEntityNode, KnowledgeGraph, RelationType
from src.graph.reading_graph import ReadingGraph
from src.krm.models import (
    ContainerUnit,
    KnowledgeDocument,
    ParagraphBlock,
    StyledTextSpan,
    TextLineInline,
)
from src.plugins.runtime import load_plugin_analyzers
from src.plugins.signing import build_plugin_payload, generate_keypair, sign_plugin


_SAMPLE = Path(__file__).resolve().parents[1] / "fixtures" / "plugins" / "test_plugin"
_PLUGIN_MODULE = "kae_pipeline_test_plugin"


def _signed_sample(
    tmp_path: Path,
    target_recipe: str = "default",
    plugin_class: str = "TestAnalyzer",
    permissions: dict | None = None,
) -> tuple[Path, Path, Path]:
    plugins_dir = tmp_path / "plugins"
    # The directory deliberately differs from manifest id "test-plugin".
    package_dir = plugins_dir / "folder-name-does-not-match-id"
    shutil.copytree(_SAMPLE, package_dir)

    manifest_path = package_dir / "plugin.yaml"
    manifest = yaml.safe_load(manifest_path.read_text())
    entry_point = manifest["entry_points"]["analyzers"][0]
    entry_point["target_recipe"] = target_recipe
    entry_point["class"] = f"{_PLUGIN_MODULE}.{plugin_class}"
    if permissions is not None:
        manifest["permissions"].update(permissions)
    manifest["permissions"]["max_memory_mb"] = 0
    manifest["signature"] = ""
    manifest["pubkey_id"] = "test-key"
    manifest_path.write_text(yaml.safe_dump(manifest, sort_keys=False))

    private_key, public_key = generate_keypair()
    keys_dir = tmp_path / "trusted_keys"
    keys_dir.mkdir()
    (keys_dir / "test-key.pub").write_bytes(base64.b64encode(public_key))

    signature = sign_plugin(build_plugin_payload(package_dir), private_key)
    manifest["signature"] = base64.b64encode(signature).decode("ascii")
    manifest_path.write_text(yaml.safe_dump(manifest, sort_keys=False))
    return plugins_dir, keys_dir, package_dir


def test_signed_plugin_runs_only_in_sandbox(tmp_path: Path) -> None:
    plugins_dir, keys_dir, _ = _signed_sample(tmp_path)
    assert _PLUGIN_MODULE not in sys.modules

    analyzers = load_plugin_analyzers(plugins_dir, keys_dir)
    assert [analyzer.manifest.name for analyzer in analyzers] == [
        f"plugin:test-plugin:{_PLUGIN_MODULE}.TestAnalyzer"
    ]
    # Discovery verifies metadata but must not import untrusted code in parent.
    assert _PLUGIN_MODULE not in sys.modules

    doc = KnowledgeDocument(title="Sandbox smoke")
    kg = KnowledgeGraph()
    runner = PipelineRunner(analyzers)
    runner.execute(doc, ReadingGraph(), kg)

    assert runner.failures == []
    assert kg.get_entity("test-entity-1") is not None
    assert kg.to_json_dict()["edges"][0]["provenance_analyzer"] == "test-plugin"
    # The module was imported by the child process only.
    assert _PLUGIN_MODULE not in sys.modules


def test_tampered_plugin_code_is_rejected(tmp_path: Path) -> None:
    plugins_dir, keys_dir, package_dir = _signed_sample(tmp_path)
    analyzer_path = package_dir / f"{_PLUGIN_MODULE}.py"
    analyzer_path.write_text(analyzer_path.read_text() + "\n# modified after signing\n")

    assert load_plugin_analyzers(plugins_dir, keys_dir) == []


def test_unsigned_plugin_is_rejected(tmp_path: Path) -> None:
    plugins_dir = tmp_path / "plugins"
    shutil.copytree(_SAMPLE, plugins_dir / "unsigned-folder")

    assert load_plugin_analyzers(plugins_dir, tmp_path / "keys") == []


def test_recipe_filter_and_environment_factory(tmp_path: Path, monkeypatch) -> None:
    plugins_dir, keys_dir, _ = _signed_sample(tmp_path, "recipe.special")

    assert load_plugin_analyzers(plugins_dir, keys_dir, target_recipe="default") == []
    assert len(load_plugin_analyzers(plugins_dir, keys_dir, target_recipe="special")) == 1

    monkeypatch.setenv("KAE_PLUGINS_DIR", str(plugins_dir))
    monkeypatch.setenv("KAE_TRUSTED_KEYS_DIR", str(keys_dir))
    monkeypatch.setenv("KAE_PLUGIN_RECIPE", "special")
    names = [analyzer.manifest.name for analyzer in create_configured_pipeline()]
    assert f"plugin:test-plugin:{_PLUGIN_MODULE}.TestAnalyzer" in names

    # Symmetric recipe matching: KAE_PLUGIN_RECIPE=recipe.special matches "special".
    assert len(load_plugin_analyzers(plugins_dir, keys_dir, target_recipe="recipe.special")) == 1
    plugins_short, keys_short, _ = _signed_sample(tmp_path / "short", "special")
    assert len(load_plugin_analyzers(plugins_short, keys_short, target_recipe="recipe.special")) == 1


def test_empty_trusted_keys_env_uses_data_dir_not_plugins_dir(
    tmp_path: Path, monkeypatch
) -> None:
    plugins_dir, keys_dir, _ = _signed_sample(tmp_path)
    # Place the trusted key inside plugins/trusted_keys only; an empty
    # KAE_TRUSTED_KEYS_DIR must fall back to KAE_DATA_DIR/trusted_keys instead.
    shutil.copytree(keys_dir, plugins_dir / "trusted_keys")
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    monkeypatch.setenv("KAE_PLUGINS_DIR", str(plugins_dir))
    monkeypatch.setenv("KAE_DATA_DIR", str(data_dir))
    monkeypatch.setenv("KAE_TRUSTED_KEYS_DIR", "")
    monkeypatch.setenv("KAE_PLUGIN_RECIPE", "")

    names = [analyzer.manifest.name for analyzer in create_configured_pipeline()]
    assert f"plugin:test-plugin:{_PLUGIN_MODULE}.TestAnalyzer" not in names

    shutil.copytree(keys_dir, data_dir / "trusted_keys")
    names = [analyzer.manifest.name for analyzer in create_configured_pipeline()]
    assert f"plugin:test-plugin:{_PLUGIN_MODULE}.TestAnalyzer" in names


def test_tombstone_without_read_is_isolated_not_fatal(tmp_path: Path) -> None:
    plugins_dir, keys_dir, _ = _signed_sample(
        tmp_path,
        plugin_class="RejectingDeltaPlugin",
        permissions={
            "krm_permissions": ["TOMBSTONE"],
            "rg_permissions": [],
            "kg_permissions": ["MUTATE_ENTITIES"],
        },
    )
    doc, rg, kg = _document_and_graphs()
    runner = PipelineRunner(
        load_plugin_analyzers(plugins_dir, keys_dir) + [_FollowingAnalyzer()]
    )
    runner.execute(
        doc,
        rg,
        kg,
        context={"case": "unauthorized", "first_id": "paragraph-1", "second_id": "paragraph-2"},
    )
    assert len(runner.failures) == 1
    assert kg.get_entity("must-not-survive") is None
    assert kg.get_entity("following-analyzer").name == "Continued"


def _document_and_graphs() -> tuple[KnowledgeDocument, ReadingGraph, KnowledgeGraph]:
    paragraphs = [
        ParagraphBlock(
            id=f"paragraph-{number}",
            inlines=[TextLineInline(spans=[StyledTextSpan(text=text)])],
        )
        for number, text in enumerate(("First paragraph", "Second paragraph"), start=1)
    ]
    doc = KnowledgeDocument(
        title="PDP-11 sandbox state",
        root_containers=[ContainerUnit(title="Chapter", children=paragraphs)],
        metadata={"source_label": "integration-test"},
    )
    rg = ReadingGraph()
    rg.add_step(paragraphs[0].id, paragraphs[1].id)
    kg = KnowledgeGraph()
    kg.add_entity(KGEntityNode(id="existing-entity", name="Existing entity"))
    kg.add_edge(paragraphs[0].id, "existing-entity", RelationType.MENTIONS_ENTITY)
    return doc, rg, kg


def test_sandbox_receives_serialized_document_context_and_graphs(tmp_path: Path) -> None:
    plugins_dir, keys_dir, _ = _signed_sample(tmp_path, plugin_class="StateEchoPlugin")
    doc, rg, kg = _document_and_graphs()
    original_rg = rg.to_json_dict()
    original_kg = kg.to_json_dict()
    context = {"request_id": "request-42", "options": {"pages": [1, 2]}}

    runner = PipelineRunner(load_plugin_analyzers(plugins_dir, keys_dir))
    runner.execute(doc, rg, kg, context=context)

    assert runner.failures == []
    received = json.loads(kg.get_entity("received-state").name)
    assert received["document"]["type"] == "KnowledgeDocument"
    assert received["document"]["title"] == "PDP-11 sandbox state"
    assert received["document"]["metadata"] == {"source_label": "integration-test"}
    first = received["document"]["root_containers"][0]["children"][0]
    assert first["id"] == "paragraph-1"
    assert first["inlines"][0]["spans"][0]["text"] == "First paragraph"
    assert received["reading_graph"] == original_rg
    assert received["knowledge_graph"] == original_kg
    assert received["context"] == context


def test_sandbox_receives_no_state_without_read_permissions(tmp_path: Path) -> None:
    plugins_dir, keys_dir, _ = _signed_sample(
        tmp_path,
        plugin_class="StateEchoPlugin",
        permissions={
            "krm_permissions": [],
            "rg_permissions": [],
            "kg_permissions": ["MUTATE_ENTITIES"],
        },
    )
    doc, rg, kg = _document_and_graphs()
    runner = PipelineRunner(load_plugin_analyzers(plugins_dir, keys_dir))
    runner.execute(doc, rg, kg, context={"request_id": "request-43"})

    assert runner.failures == []
    received = json.loads(kg.get_entity("received-state").name)
    assert received == {
        "document": None,
        "reading_graph": None,
        "knowledge_graph": None,
        "context": {"request_id": "request-43"},
    }
    assert kg.get_entity("existing-entity").name == "Existing entity"


class _FollowingAnalyzer(BaseAnalyzer):
    def __init__(self) -> None:
        super().__init__(
            AnalyzerManifest(
                name="FollowingAnalyzer",
                version="1.0.0",
                description="Prove the pipeline continues after a plugin fails",
                kg_permissions={KGPermission.MUTATE_ENTITIES},
            )
        )

    def run(self, doc, rg, kg, context=None) -> None:
        kg.add_entity(KGEntityNode(id="following-analyzer", name="Continued"))


@pytest.mark.parametrize(
    ("case", "error_message"),
    [
        ("unauthorized", "lacks KRM permission TOMBSTONE"),
        ("malformed", "Malformed payload"),
        ("cyclic", "creates a cycle"),
    ],
)
def test_invalid_delta_leaves_state_whole_and_pipeline_continues(
    tmp_path: Path, case: str, error_message: str
) -> None:
    plugins_dir, keys_dir, _ = _signed_sample(
        tmp_path, plugin_class="RejectingDeltaPlugin"
    )
    doc, rg, kg = _document_and_graphs()
    original_rg = rg.to_json_dict()
    original_kg = kg.to_json_dict()
    runner = PipelineRunner(
        load_plugin_analyzers(plugins_dir, keys_dir) + [_FollowingAnalyzer()]
    )

    runner.execute(
        doc,
        rg,
        kg,
        context={"case": case, "first_id": "paragraph-1", "second_id": "paragraph-2"},
    )

    assert len(runner.failures) == 1
    failed_name, error = runner.failures[0]
    assert failed_name == f"plugin:test-plugin:{_PLUGIN_MODULE}.RejectingDeltaPlugin"
    assert error_message in error
    assert kg.get_entity("must-not-survive") is None
    assert kg.get_entity("following-analyzer").name == "Continued"
    assert kg.get_entity("existing-entity").name == "Existing entity"
    assert kg.to_json_dict()["edges"] == original_kg["edges"]
    assert rg.to_json_dict() == original_rg
    assert [block.id for block in doc.root_containers[0].children] == [
        "paragraph-1", "paragraph-2"
    ]
    assert all(not block.is_tombstoned for block in doc.root_containers[0].children)
    assert doc.title == "PDP-11 sandbox state"
