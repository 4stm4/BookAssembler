"""
Unit tests for PyJobKit integration layer with KAE and FastAPI REST/SSE/WS endpoints.

Tests:
1. Job submission to PyJobKit via PyJobKitBridge.
2. Custom job handler registration and progress reporting.
3. FastAPI SSE stream endpoint (/api/v1/jobs/stream).
4. FastAPI WebSocket endpoint (/api/v1/ws/jobs/{job_id}).
"""

import asyncio
from importlib import import_module
import json
import time
from typing import Any, Dict, List
from uuid import uuid4

from fastapi.testclient import TestClient
import pytest
from pyjobkit import ExecContext
from src.api.app import create_app
from src.jobs.pyjobkit_bridge import KAEGenericExecutor, PyJobKitBridge
from src.krm.models import KnowledgeDocument


def test_submit_kae_job_lifecycle() -> None:
    """
    Tests submitting a job to pyjobkit via PyJobKitBridge and verifying lifecycle events.
    """
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)

    bridge = PyJobKitBridge()

    # Custom handler for document processing
    async def custom_doc_handler(
        job_id: str,
        payload: Dict[str, Any],
        ctx: ExecContext,
    ) -> Dict[str, Any]:
        await ctx.set_progress(0.5, message="Parsing KRM structure...")
        await asyncio.sleep(0.01)
        await ctx.set_progress(1.0, message="Knowledge Assembly Complete")
        return {"processed_nodes": 42, "status": "SUCCESS"}

    bridge.register_handler("krm_processing", custom_doc_handler)

    events_captured: List[Dict[str, Any]] = []

    async def run_test() -> None:
        queue = bridge.subscribe_global_events()

        job_id = await bridge.submit_kae_job(
            job_type="krm_processing",
            payload={"document_uri": "s3://bucket/doc.pdf"},
        )
        assert job_id is not None
        assert isinstance(job_id, str)

        # Wait for events to process
        while len(events_captured) < 4:
            try:
                evt = await asyncio.wait_for(queue.get(), timeout=1.5)
                events_captured.append(evt)
                if evt.get("event") in ("job_completed", "job_failed"):
                    break
            except asyncio.TimeoutError:
                break

        bridge.unsubscribe_global_events(queue)
        await bridge.stop_worker()

    loop.run_until_complete(run_test())
    loop.close()

    assert len(events_captured) >= 3
    event_names = [e["event"] for e in events_captured]
    assert "job_started" in event_names
    assert "job_progress" in event_names
    assert "job_completed" in event_names


def test_fastapi_sse_stream_endpoint() -> None:
    """
    Tests SSE endpoint registration and PyJobKitBridge event stream queue logic.
    """
    app = create_app()
    bridge: PyJobKitBridge = app.state.pyjobkit_bridge

    # Check SSE endpoint is registered on FastAPI app
    routes = [route.path for route in app.routes if hasattr(route, "path")]
    assert "/api/v1/jobs/stream" in routes

    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)

    async def run_sse_test() -> None:
        queue = bridge.subscribe_global_events()

        job_id = await bridge.submit_kae_job(
            job_type="graph_generation",
            payload={"graph_type": "KNOWLEDGE_GRAPH"},
        )

        event = await asyncio.wait_for(queue.get(), timeout=2.0)
        assert event["job_id"] == job_id
        assert event["event"] == "job_started"

        bridge.unsubscribe_global_events(queue)
        await bridge.stop_worker()

    loop.run_until_complete(run_sse_test())
    loop.close()


def test_fastapi_websocket_endpoint_tracking() -> None:
    """
    Tests WebSocket endpoint registration and job-specific PyJobKit event subscription.
    """
    app = create_app()
    bridge: PyJobKitBridge = app.state.pyjobkit_bridge

    # Check WS endpoint is registered on FastAPI app
    routes = [route.path for route in app.routes if hasattr(route, "path")]
    assert "/api/v1/ws/jobs/{job_id}" in routes

    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)

    async def run_ws_test() -> None:
        job_id = "test_ws_job_456"
        job_queue = bridge.subscribe_job_events(job_id)

        await bridge.publish_event({
            "event": "job_started",
            "job_id": job_id,
            "job_type": "test_type",
            "progress": 0.0,
        })

        evt = await asyncio.wait_for(job_queue.get(), timeout=1.0)
        assert evt["job_id"] == job_id
        assert evt["event"] == "job_started"

        bridge.unsubscribe_job_events(job_id, job_queue)
        await bridge.stop_worker()

    loop.run_until_complete(run_ws_test())
    loop.close()


def test_sqlite_backend_persists_job_records_and_exposes_stats(tmp_path) -> None:
    """SQLBackend persists completed job records in SQLite across bridge instances."""
    db_file = str(tmp_path / "pyjobkit.db")

    async def _run() -> None:
        bridge = PyJobKitBridge(db_path=db_file, max_concurrency=2, poll_interval=0.02)
        await bridge.init()

        async def _echo(task_id: str, payload: Dict[str, Any], ctx: ExecContext) -> Dict[str, Any]:
            await ctx.set_progress(1.0, message="done")
            return {"echo": payload.get("val")}

        bridge.register_handler("echo_sql", _echo)
        task_id = await bridge.submit_kae_job(
            "echo_sql", {"val": 123}, priority=20, max_attempts=2, tags=["unit"],
        )
        for _ in range(100):
            info = await bridge.get_job_info(task_id)
            if info and str(info.get("status", "")).lower() in ("success", "successful", "completed"):
                break
            await asyncio.sleep(0.02)

        stats = await bridge.queue_stats()
        assert stats["backend"] == "sqlite"
        assert stats["worker_running"] is True
        assert "echo_sql" in stats["registered_handlers"]
        assert info is not None
        assert info["result"] == {"echo": 123}
        await bridge.stop_worker()

        # Re-open a fresh bridge on the same SQLite DB and verify record persisted.
        bridge2 = PyJobKitBridge(db_path=db_file)
        persisted = await bridge2.get_job_info(task_id)
        assert persisted is not None
        assert persisted["result"] == {"echo": 123}
        await bridge2.stop_worker()

    asyncio.run(_run())


def test_pyjobkit_status_and_registered_kae_executors(tmp_path, monkeypatch) -> None:
    """FastAPI app registers all 5 real KAE pyjobkit executors and exposes /api/v1/pyjobkit/status."""
    from fastapi.testclient import TestClient

    monkeypatch.setenv("KAE_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("KAE_SSD_PATH", str(tmp_path / "ssd"))
    app = create_app()
    with TestClient(app) as client:
        r = client.get("/api/v1/pyjobkit/status")
        assert r.status_code == 200
        data = r.json()
        assert data["backend"] == "sqlite"
        assert data["worker_running"] is True
        for name in ("import_upload", "import_sep", "translate", "reconstruct_diagrams", "assemble"):
            assert name in data["registered_handlers"]


@pytest.fixture
def sqlite_app_env(tmp_path, monkeypatch):
    monkeypatch.setenv("KAE_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("KAE_SSD_PATH", str(tmp_path / "uploads"))
    monkeypatch.setenv("KAE_PYJOBKIT_BACKEND", "sqlite")
    return tmp_path


def _wait_for_job(client, url, status):
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        response = client.get(url)
        if response.status_code == 200 and response.json()["status"] == status:
            return response.json()
        time.sleep(0.02)
    pytest.fail(f"Job did not reach {status}")


def test_queued_upload_resumes_after_restart(sqlite_app_env, monkeypatch):
    app = create_app()
    monkeypatch.setattr(app.state.pyjobkit_bridge, "start_worker", lambda: None)
    with TestClient(app) as client:
        response = client.post("/api/v1/documents/upload", files={"file": ("queued.pdf", b"test")})
        assert response.status_code == 201
        job_id = response.json()["job_id"]
        status_url = f"/api/v1/jobs/{job_id}/status"
        before = client.get(status_url).json()
        assert before["status"] == "RUNNING"
        assert not (sqlite_app_env / "docs" / f"{job_id}.json").exists()

    monkeypatch.setattr(
        "src.adapters.pdf_adapter.PdfSourceAdapter.parse",
        lambda self, stream, source_uri: KnowledgeDocument(source_uri=source_uri, title="Restored"),
    )
    monkeypatch.setattr(import_module("src.api.app"), "create_configured_pipeline", lambda: [])
    with TestClient(create_app()) as client:
        after = _wait_for_job(client, status_url, "COMPLETED")
        assert after["created_at"] == before["created_at"]
        assert client.get(f"/api/v1/jobs/{job_id}/result").json()["title"] == "Restored"


def test_failed_import_has_one_terminal_event(sqlite_app_env, monkeypatch):
    def fail(*_args):
        raise ValueError("mock parse error")

    monkeypatch.setattr("src.adapters.pdf_adapter.PdfSourceAdapter.parse", fail)
    app = create_app()
    bridge = app.state.pyjobkit_bridge
    sent = []
    publish = bridge.publish_event

    async def capture(event):
        sent.append(event)
        await publish(event)

    monkeypatch.setattr(bridge, "publish_event", capture)
    with TestClient(app) as client:
        response = client.post("/api/v1/documents/upload", files={"file": ("failed.pdf", b"test")})
        assert response.status_code == 201
        job_id = response.json()["job_id"]
        _wait_for_job(client, f"/api/v1/jobs/{job_id}/status", "FAILED")
        [task_id] = [event["task_id"] for event in sent if event["event"] == "job_started"]
        _wait_for_job(client, f"/api/v1/pyjobkit/jobs/{task_id}", "failed")
    assert [event["event"] for event in sent if event["event"] in {"job_failed", "job_completed"}] == [
        "job_failed",
    ]


@pytest.mark.parametrize("cancel_through_queue", [False, True])
def test_cancelled_queued_translation_can_be_started_again(sqlite_app_env, monkeypatch, cancel_through_queue):
    from src.assembler.translator import Target

    job_id = str(uuid4())
    docs = sqlite_app_env / "docs"
    docs.mkdir()
    (docs / f"{job_id}.json").write_text(json.dumps({"_source_uri": "workspace://test.txt", "containers": []}))
    monkeypatch.setattr(
        "src.assembler.translator.translation_targets",
        lambda: [Target("Test", "https://agent.example", "mock")],
    )
    app = create_app()
    monkeypatch.setattr(app.state.pyjobkit_bridge, "start_worker", lambda: None)
    start = f"/api/v1/jobs/{job_id}/translate/start"
    with TestClient(app) as client:
        response = client.post(start, json={})
        assert response.status_code == 200
        task = f"/api/v1/pyjobkit/jobs/{response.json()['task_id']}"
        stop = f"{task}/cancel" if cancel_through_queue else f"/api/v1/jobs/{job_id}/translate/stop"
        assert client.post(stop).status_code == 200
        assert client.get(task).json()["status"] == "cancelled"
        restart = client.post(start, json={})
        assert restart.status_code == 200
        assert restart.json()["task_id"] != response.json()["task_id"]


def test_unknown_queue_task_returns_not_found(sqlite_app_env):
    with TestClient(create_app()) as client:
        endpoint = f"/api/v1/pyjobkit/jobs/{uuid4()}"
        assert client.get(endpoint).status_code == 404
        assert client.post(f"{endpoint}/cancel").status_code == 404


if __name__ == "__main__":
    test_submit_kae_job_lifecycle()
    test_fastapi_sse_stream_endpoint()
    test_fastapi_websocket_endpoint_tracking()
    print("ALL PYJOBKIT INTEGRATION TESTS PASSED PERFECTLY!")
