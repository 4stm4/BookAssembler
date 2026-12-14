"""Unit tests for OpenAI-compatible agent routing across all roles."""

import base64
import io
import json
import urllib.error
from pathlib import Path
from unittest.mock import patch

import pytest

from src.agents import router
from src.agents.manager.router import AgentRouter, vision_generate
from src.analyzers.llm_refinement import LLMRefinementAnalyzer
from src.assembler import translator


class _Resp:
    def __init__(self, body: dict) -> None:
        self._raw = json.dumps(body).encode()

    def read(self) -> bytes:
        return self._raw

    def __enter__(self) -> "_Resp":
        return self

    def __exit__(self, *_a) -> bool:
        return False


def _write_agents(tmp_path: Path, entries: list[dict]) -> str:
    p = tmp_path / "agents.json"
    p.write_text(json.dumps(entries))
    return str(p)


@pytest.fixture
def gateway_binding(monkeypatch):
    monkeypatch.setenv("KAE_AGENT_CREDENTIALS", json.dumps({
        "test-gateway": {
            "host": "https://gateway.example",
            "api_key_env": "TEST_AGENT_API_KEY",
        },
    }))


def test_agent_credential_is_limited_to_the_bound_endpoint(gateway_binding, monkeypatch):
    monkeypatch.setenv("TEST_AGENT_API_KEY", "test-key")
    agent = {
        "kind": "openai", "host": "https://gateway.example/", "credential_id": "test-gateway",
    }
    assert router._token_for_agent(agent) == "test-key"
    assert router._token_for_agent({**agent, "host": "https://other.example"}) is None
    assert router._token_for_agent({**agent, "credential_id": "unknown"}) is None


def test_agent_config_requires_an_operator_binding(gateway_binding, monkeypatch, tmp_path):
    from fastapi.testclient import TestClient
    from src.api.app import create_app

    monkeypatch.setenv("KAE_DATA_DIR", str(tmp_path / "state"))
    monkeypatch.setenv("KAE_SSD_PATH", str(tmp_path))
    monkeypatch.setenv("KAE_PYJOBKIT_BACKEND", "memory")
    monkeypatch.setattr(router, "_probe_openai", lambda *_: (True, ["mock"]))
    _write_agents(tmp_path, [])
    with TestClient(create_app()) as client:
        endpoint = "/api/v1/agents/config"
        agent = {"name": "Test", "kind": "openai", "host": "https://gateway.example"}
        assert client.post(endpoint, json={**agent, "api_key_env": "TEST_AGENT_API_KEY"}).status_code == 422
        binding = {**agent, "credential_id": "test-gateway"}
        assert client.post(endpoint, json={**binding, "host": "https://other.example"}).status_code == 422
        assert client.post(endpoint, json=binding).status_code == 200
        [saved] = client.get(endpoint).json()["agents"]
        assert saved["credential_id"] == "test-gateway"
        assert "api_key_env" not in saved


def test_probe_openai_sends_bearer_and_lists_models(monkeypatch):
    seen = {}

    def fake_open(req, timeout=None):
        seen["url"] = req.full_url
        seen["auth"] = req.get_header("Authorization")
        return _Resp({"data": [{"id": "glm-5.3-flash"}, {"id": "auto"}]})

    monkeypatch.setattr(router.urllib.request, "urlopen", fake_open)
    ok, models = router._probe_openai("https://gateway.example/", "secret-token")
    assert ok is True
    assert models == ["glm-5.3-flash", "auto"]
    assert seen["url"] == "https://gateway.example/v1/models"
    assert seen["auth"] == "Bearer secret-token"


@pytest.mark.parametrize("role", ["ocr", "vision", "table", "formula", "translate", "refine"])
def test_pick_routes_openai_agent_for_all_roles(monkeypatch, tmp_path, role, gateway_binding):
    entries = [{
        "name": "Test gateway",
        "host": "https://gateway.example",
        "kind": "openai",
        "active_model": "glm-5.3-flash",
        "api_key_env": "TEST_AGENT_API_KEY",
        "roles": ["ocr", "vision", "table", "formula", "translate", "refine"],
    }]
    monkeypatch.setenv("TEST_AGENT_API_KEY", "test-key")
    monkeypatch.setattr(router, "AGENTS_CONFIG_PATH", _write_agents(tmp_path, entries))
    monkeypatch.setattr(router, "_LEGACY_PATH", "/nowhere")
    seen = {}

    def fake_probe(host, token=None):
        seen.update(host=host, token=token)
        return True, ["glm-5.3-flash", "auto"]

    monkeypatch.setattr(router, "_probe_openai", fake_probe)
    host, model, kind = router.pick(role)
    assert (host, model, kind) == ("https://gateway.example", "glm-5.3-flash", "openai")
    assert seen["token"] == "test-key"


def test_call_infer_openai_multimodal_ocr_and_jpeg_mime(monkeypatch, tmp_path, gateway_binding):
    entries = [{
        "name": "Test gateway",
        "host": "https://gateway.example",
        "kind": "openai",
        "active_model": "glm-5.3-flash",
        "api_key_env": "TEST_AGENT_API_KEY",
        "roles": ["ocr", "vision"],
    }]
    monkeypatch.setenv("TEST_AGENT_API_KEY", "tok-123")
    monkeypatch.setattr(router, "AGENTS_CONFIG_PATH", _write_agents(tmp_path, entries))
    monkeypatch.setattr(router, "_LEGACY_PATH", "/nowhere")
    seen = {}

    def fake_open(req, timeout=None):
        seen["url"] = req.full_url
        seen["auth"] = req.get_header("Authorization")
        seen["body"] = json.loads(req.data.decode())
        return _Resp({"choices": [{"message": {"content": '{"text": "TEST SCAN"}'}}]})

    monkeypatch.setattr(router.urllib.request, "urlopen", fake_open)
    jpeg_bytes = b"\xff\xd8\xff\xe0fakejpeg"
    out = router.call_infer(
        "https://gateway.example",
        "ocr",
        image_png=jpeg_bytes,
        prompt="Transcribe",
        kind="openai",
        model="glm-5.3-flash",
        attempts=1,
    )
    assert out == '{"text": "TEST SCAN"}'
    assert seen["url"] == "https://gateway.example/v1/chat/completions"
    assert seen["auth"] == "Bearer tok-123"
    assert seen["body"]["model"] == "glm-5.3-flash"
    assert seen["body"]["reasoning_effort"] == "low"
    parts = seen["body"]["messages"][0]["content"]
    assert parts[0] == {"type": "text", "text": "Transcribe"}
    assert parts[1]["image_url"]["url"].startswith("data:image/jpeg;base64,")


def test_call_infer_openai_retries_without_reasoning_effort_on_400(monkeypatch, tmp_path):
    monkeypatch.setattr(router, "AGENTS_CONFIG_PATH", _write_agents(tmp_path, []))
    monkeypatch.setattr(router, "_LEGACY_PATH", "/nowhere")
    bodies = []

    def fake_open(req, timeout=None):
        body = json.loads(req.data.decode())
        bodies.append(body)
        if "reasoning_effort" in body:
            raise urllib.error.HTTPError(
                req.full_url, 400, "Bad Request", {}, io.BytesIO(b'{"error":"unknown field"}')
            )
        return _Resp({"choices": [{"message": {"content": "Перевод готов"}}]})

    monkeypatch.setattr(router.urllib.request, "urlopen", fake_open)
    out = router.call_infer(
        "https://gateway.example",
        "translate",
        prompt="Translate this",
        kind="openai",
        model="glm-5.3-flash",
        attempts=1,
    )
    assert out == "Перевод готов"
    assert len(bodies) == 2
    assert "reasoning_effort" in bodies[0]
    assert "reasoning_effort" not in bodies[1]


def test_agent_router_discovers_openai_vision_and_calls_vision_generate(monkeypatch, tmp_path):
    entries = [{
        "name": "Test gateway",
        "host": "https://gateway.example",
        "kind": "openai",
        "active_model": "glm-5.3-flash",
        "api_key_env": "TEST_AGENT_API_KEY",
        "roles": ["vision"],
    }]
    monkeypatch.setenv("KAE_SSD_PATH", str(tmp_path))
    monkeypatch.setenv("TEST_AGENT_API_KEY", "tok")
    _write_agents(tmp_path, entries)
    monkeypatch.setattr(router, "_probe_openai", lambda h, t=None: (True, ["glm-5.3-flash"]))

    ar = AgentRouter(hosts=["http://unreachable:11434"])
    assert ar.discover_vision() is True
    route = ar.route("vision")
    assert route == {
        "host": "https://gateway.example",
        "model": "glm-5.3-flash",
        "kind": "openai",
    }

    with patch.object(router, "call_infer", return_value="\\alpha + \\beta") as mock_call:
        out = vision_generate(
            route["host"],
            route["model"],
            "Extract LaTeX",
            base64.b64encode(b"\x89PNG\r\n\x1a\n").decode(),
            kind="openai",
        )
    assert out == "\\alpha + \\beta"
    assert mock_call.call_args.kwargs["kind"] == "openai"


def test_translation_targets_includes_openai_and_prefers_remote(monkeypatch, tmp_path):
    entries = [
        {
            "name": "Test gateway",
            "host": "https://gateway.example",
            "kind": "openai",
            "active_model": "glm-5.3-flash",
            "api_key_env": "TEST_AGENT_API_KEY",
            "roles": ["translate"],
        },
        {
            "name": "Local Ollama",
            "host": "http://host.docker.internal:11434",
            "kind": "ollama",
            "active_model": "granite4.2:3b",
            "roles": ["translate"],
        },
    ]
    monkeypatch.setattr(router, "AGENTS_CONFIG_PATH", _write_agents(tmp_path, entries))
    monkeypatch.setattr(router, "_LEGACY_PATH", "/nowhere")
    monkeypatch.setattr(router, "_probe_openai", lambda h, t=None: (True, ["glm-5.3-flash"]))
    monkeypatch.setattr(router, "_probe_ollama", lambda h: (True, ["granite4.2:3b"]))

    targets = translator.translation_targets()
    assert targets
    assert all(t.kind == "openai" and t.model == "glm-5.3-flash" for t in targets)


def test_llm_refinement_uses_router_refine_agent(monkeypatch):
    monkeypatch.setattr(router, "pick", lambda role: ("https://gateway.example", "glm-5.3-flash", "openai"))
    analyzer = LLMRefinementAnalyzer()
    assert analyzer._check_availability() is True


def test_scan_ink_rasterizes_large_masks_to_png_asset(tmp_path):
    from src.assembler.latex_builder import _INK_ASSET_DIR, _scan_ink

    # > 800 distinct rectangles (checkerboard) triggers PNG asset instead of huge TikZ fill paths
    runs = [(r, c + (r % 2), c + (r % 2) + 1) for r in range(30) for c in range(0, 60, 2)]
    scan = {"box": [0.1, 0.2, 0.9, 0.8], "shape": [30, 61], "runs": runs}
    token = _INK_ASSET_DIR.set(str(tmp_path))
    try:
        tex = _scan_ink(scan, 210.0, 297.0, (0.0, 0.0), "")
    finally:
        _INK_ASSET_DIR.reset(token)
    assert "\\includegraphics[" in tex
    assert "\\fill" not in tex
    pngs = list(tmp_path.glob("ink_*.png"))
    assert len(pngs) == 1
    assert pngs[0].read_bytes().startswith(b"\x89PNG\r\n\x1a\n")


def test_translation_language_alias_ru_matches_russian():
    from src.assembler.latex_builder import _translated
    from src.krm.models import ParagraphBlock

    p = ParagraphBlock()
    p.metadata = {"translations": {"Russian": {"target_text": "Защёлка данных"}}}
    assert _translated(p, "Data latch", "ru") == "Защёлка данных"
    assert _translated(p, "Data latch", "Russian") == "Защёлка данных"
    assert translator._segment(p, "ru")["target_text"] == "Защёлка данных"


def test_ephemera_blocks_are_excluded_from_rg_isolation_invariants():
    from src.analyzers.pipeline import PipelineRunner
    from src.analyzers.reading_order import ReadingOrderAnalyzer
    from src.graph.knowledge_graph import KnowledgeGraph
    from src.graph.reading_graph import ReadingGraph
    from src.krm.models import (
        ContainerUnit,
        EphemeraBlock,
        KnowledgeDocument,
        ParagraphBlock,
    )

    p1, p2, eph = ParagraphBlock(), ParagraphBlock(), EphemeraBlock()
    doc = KnowledgeDocument(
        root_containers=[ContainerUnit(title="Ch", children=[p1, eph, p2])]
    )
    rg = ReadingGraph()
    runner = PipelineRunner([ReadingOrderAnalyzer()])
    runner.execute(doc, rg, KnowledgeGraph())
    violations = rg.validate_invariants(
        runner._container_members(doc), runner._live_block_ids(doc)
    )
    assert violations == []


def test_positional_page_renders_russian_translation_instead_of_printed_lines():
    from src.assembler.page_assembler import PageSlot, _render_positional
    from src.krm.models import (
        NormalizedRect,
        ParagraphBlock,
        StyledTextSpan,
        TextLineInline,
        VisualLayout,
    )

    p = ParagraphBlock(
        inlines=[TextLineInline(spans=[StyledTextSpan(text="Low Input Load Current")])],
        visual_layout=VisualLayout(
            bounding_box=NormalizedRect(0.1, 0.2, 0.8, 0.25),
            page_or_screen_index=0,
        ),
        metadata={
            "printed_lines": [{"text": "Low Input Load Current", "box": [0.1, 0.2, 0.8, 0.25], "size": 10.0, "part": "body"}],
            "translations": {"Russian": {"target_text": "Низкий входной ток нагрузки"}},
        },
    )
    tex = _render_positional(PageSlot(page_index=0, role="diagram", blocks=[p]), "Russian")
    assert "Низкий входной ток нагрузки" in tex
    assert "Low Input Load Current" not in tex
