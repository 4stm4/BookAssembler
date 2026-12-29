import base64
import hashlib
import hmac
from secrets import token_hex
import time

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from src.api.app import create_app


def _sign_session(user: str, password: str, expiry: int) -> str:
    mac = hmac.new(password.encode(), f"kae-session:{user}:{expiry}".encode(), hashlib.sha256).hexdigest()
    return f"{expiry}.{mac}"


@pytest.fixture(autouse=True)
def isolated_api(monkeypatch, tmp_path):
    monkeypatch.setenv("KAE_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("KAE_SSD_PATH", str(tmp_path / "ssd"))
    monkeypatch.setenv("KAE_PYJOBKIT_BACKEND", "memory")


def test_api_accepts_basic_and_expiring_gateway_session_cookie(monkeypatch):
    user = "проверка"
    password = f"{token_hex(12)}:тест"
    monkeypatch.setenv("KAE_AUTH_USER", user)
    monkeypatch.setenv("KAE_AUTH_PASSWORD", password)
    payload = base64.b64encode(f"{user}:{password}".encode()).decode()
    now = int(time.time())
    session = _sign_session(user, password, now + 3600)
    expired = _sign_session(user, password, now - 10)
    legacy = hmac.new(password.encode(), f"kae-session:{user}".encode(), hashlib.sha256).hexdigest()
    tampered = f"{now + 7200}.{session.split('.', 1)[1]}"

    with TestClient(create_app()) as client:
        response = client.get("/api/v1/documents")
        assert response.status_code == 401
        assert response.headers["WWW-Authenticate"].startswith("Basic ")
        assert client.get("/api/v1/documents", headers={"Authorization": "Basic *"}).status_code == 401
        assert client.get("/api/v1/documents", headers={"Authorization": f"Basic {payload}"}).status_code == 200
        with pytest.raises(WebSocketDisconnect) as closed:
            with client.websocket_connect("/api/v1/ws/jobs/fixture"):
                pytest.fail("Unauthenticated connection was accepted")
        assert closed.value.code == 1008

        for bad in (token_hex(32), legacy, expired, tampered):
            client.cookies.set("kae_session", bad)
            assert client.get("/api/v1/documents").status_code == 401
        client.cookies.set("kae_session", session)
        assert client.get("/api/v1/documents").status_code == 200
        with client.websocket_connect("/api/v1/ws/jobs/fixture"):
            pass


def test_rest_auth_preserves_dev_mode_mcp_and_corpus_bearer_scope(monkeypatch):
    monkeypatch.delenv("KAE_AUTH_PASSWORD", raising=False)
    with TestClient(create_app()) as client:
        assert client.get("/api/v1/documents").status_code == 200

    mcp_token = token_hex(24)
    corpus_token = token_hex(24)
    monkeypatch.setenv("KAE_AUTH_PASSWORD", token_hex(24))
    monkeypatch.setenv("KAE_LEARNING_MCP_TOKEN", mcp_token)
    monkeypatch.setenv("KAE_CORPUS_OPERATOR_TOKEN", corpus_token)
    with TestClient(create_app(), base_url="http://localhost") as client:
        mcp_headers = {"Authorization": f"Bearer {mcp_token}", "Accept": "application/json, text/event-stream"}
        response = client.post("/mcp/learning", headers=mcp_headers, json={
            "jsonrpc": "2.0", "id": 1, "method": "initialize",
            "params": {"protocolVersion": "2025-11-25", "capabilities": {},
                       "clientInfo": {"name": "fixture", "version": "1"}},
        })
        assert response.status_code == 200
        assert client.get("/api/v1/documents", headers=mcp_headers).status_code == 401
        assert client.get("/api/v1/corpora/roots").status_code == 403
        assert client.get("/api/v1/corpora/roots", headers=mcp_headers).status_code == 403
        assert client.get("/api/v1/corpora/roots",
                          headers={"Authorization": f"Bearer {corpus_token}"}).status_code == 200
        assert client.get("/api/v1/documents",
                          headers={"Authorization": f"Bearer {corpus_token}"}).status_code == 401
