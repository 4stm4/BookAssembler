"""Protocol and access checks for the mounted learning endpoint."""

from fastapi.testclient import TestClient

from src.api.app import create_app


def test_learning_mcp_is_opt_in_and_requires_scoped_credentials(monkeypatch, tmp_path):
    monkeypatch.setenv("KAE_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("KAE_PYJOBKIT_BACKEND", "memory")
    monkeypatch.delenv("KAE_LEARNING_MCP_TOKEN", raising=False)
    with TestClient(create_app(), base_url="http://localhost") as client:
        assert client.get("/mcp/learning").status_code == 404
    monkeypatch.setenv("KAE_LEARNING_MCP_TOKEN", "fixture-learning-credential")
    with TestClient(create_app(), base_url="http://localhost") as client:
        assert client.get("/mcp/learning").status_code == 401
        headers = {"Authorization": "Bearer fixture-learning-credential",
                   "Accept": "application/json, text/event-stream"}

        def rpc(method, params=None):
            result = client.post("/mcp/learning", headers=headers,
                                 json={"jsonrpc": "2.0", "id": 1, "method": method, "params": params or {}})
            assert result.status_code == 200, result.text
            return result.json()["result"]

        result = rpc("initialize", {"protocolVersion": "2025-11-25", "capabilities": {},
                                    "clientInfo": {"name": "fixture", "version": "1"}})
        assert result["protocolVersion"] == "2025-11-25"
        tools = {item["name"]: item for item in rpc("tools/list")["tools"]}
        assert set(tools) == {"learning_capabilities", "books_search", "learning_prepare", "learning_status",
                              "learning_control", "learning_extraction", "learning_publish", "learning_manifest",
                              "learning_export_train"}
        assert tools["learning_capabilities"]["annotations"]["readOnlyHint"]
        result = rpc("tools/call", {"name": "learning_capabilities"})
        assert result["structuredContent"]["profile_supported"] is True
        assert result["structuredContent"]["storage_writable"] is True
        assert "request_id" in tools["learning_prepare"]["inputSchema"]["required"]
        unknown = rpc("tools/call", {"name": "learning_prepare", "arguments": {
            "request_id": "fixture", "objective": "Distinguish missing facts", "model": "fixture",
            "contract_version": 99, "sources": [{"book_id": "missing"}],
        }})
        assert unknown["isError"] and "unsupported_contract" in unknown["content"][0]["text"]
        manifest = rpc("resources/read", {"uri": "bookassembler://learning/contract/fact-claim/1"})
        assert '"positive"' in manifest["contents"][0]["text"]


def test_published_consumer_fixture_matches_the_contract():
    import json
    from pathlib import Path

    from src.eval.learning_contract import TrainingRecord
    from src.eval.sft_profile import Fact, compute_verdict

    path = Path(__file__).resolve().parents[1] / "fixtures" / "learning_fact_claim_v1.json"
    raw = json.loads(path.read_bytes())
    row = TrainingRecord.model_validate(raw)
    assert row.model_dump(mode="json") == raw
    info = row.input
    assert compute_verdict([Fact(p.subject, p.predicate, p.positive) for p in info.facts],
                           Fact(info.claim.subject, info.claim.predicate, info.claim.positive)) == row.target.label


def test_catalog_prefers_the_complete_import_of_the_same_pdf(monkeypatch, tmp_path):
    import json

    monkeypatch.setenv("KAE_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("KAE_PYJOBKIT_BACKEND", "memory")
    monkeypatch.setenv("KAE_LEARNING_MCP_TOKEN", "fixture-learning-credential")
    monkeypatch.delenv("KAE_SFT_CORPUS_DIR", raising=False)
    docs = tmp_path / "docs"
    docs.mkdir()
    for job, pages in (("a-full", 3), ("z-pilot", 1)):
        saved = {"title": "Shared book", "_source_type": "pdf", "_source_uri": "upload://shared.pdf",
                 "_source_sha256": "a" * 64, "page_count": 3, "page_sizes_pt": [[100, 100]] * pages,
                 "containers": [{"id": "chapter", "type": "ContainerUnit", "children": [
                     {"id": str(i), "type": "ParagraphBlock", "text": f"Physical page {i + 1}.",
                      "page_index": i, "bbox": [0.1, 0.1, 0.9, 0.2]} for i in range(pages)
                 ]}]}
        (docs / f"{job}.json").write_text(json.dumps(saved))

    with TestClient(create_app(), base_url="http://localhost") as client:
        response = client.post("/mcp/learning", headers={"Authorization": "Bearer fixture-learning-credential",
                               "Accept": "application/json, text/event-stream"},
                               json={"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                                     "params": {"name": "books_search"}})
        result = response.json()["result"]
        assert not result.get("isError"), result
        book, = result["structuredContent"]["books"]
        assert (book["book_id"], book["state"], book["prepared_pdf_pages"]) == ("a-full", "ready", 3)
