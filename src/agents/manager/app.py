"""
Manager FastAPI app (RFC 0022 §4.1). Public API for KAE agents-manager.

Endpoints:
    GET  /health                  # for KAE agent-manager probe
    POST /infer   {image_b64, task, prompt?}
    POST /ocr     {image_b64, ocr_type?}          # legacy alias for GOT-OCR clients
    POST /runner/announce  {url, secret}          # Runner discovers itself here
    GET  /metrics                 # Prometheus text exposition

Auth (Bearer): two independent tokens, KAE→Manager and Manager→Runner. See RFC.
"""

import base64
import binascii
import hmac
import logging
import time
from typing import Optional

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse, PlainTextResponse
from pydantic import BaseModel

from src.agents.manager.scheduler import Scheduler
from src.agents.tasks import (
    Priority,
    clamp_priority,
    validate_payload,
)
from src.agents.audit import AgentAudit
from src.agents.manager.announce_validation import AnnounceUrlError, validate_runner_url
from src.agents.manager.backends.base import ManualBackend, RunnerBackend
from src.agents.manager.config import ManagerConfig
from src.agents.manager.metrics import Metrics, render
from src.agents.manager.orchestrator import Orchestrator
from src.agents.manager.state import ManagerState, RunnerStatus

log = logging.getLogger(__name__)


class InferRequest(BaseModel):
    """RFC 0022 §4.4: image_b64 only for image tasks; §4.5 adds priority."""

    task: str
    image_b64: Optional[str] = None
    prompt: Optional[str] = None
    priority: Optional[int] = None


class OcrRequest(BaseModel):
    image_b64: str
    ocr_type: Optional[str] = "format"


class AnnounceRequest(BaseModel):
    url: str
    secret: str


_MAX_IMAGE_B64_BYTES = 32 * 1024 * 1024


def _decode_png(image_b64: str) -> bytes:
    if len(image_b64) > _MAX_IMAGE_B64_BYTES:
        raise HTTPException(413, "image_b64 exceeds maximum allowed size")
    try:
        return base64.b64decode(image_b64, validate=True)
    except binascii.Error as e:
        raise HTTPException(400, f"image_b64 is not valid base64: {e}") from e


def _pick_backend(cfg: ManagerConfig) -> RunnerBackend:
    kind = (cfg.backend or "manual").lower()
    if kind == "manual":
        return ManualBackend()
    if kind == "kaggle":
        from src.agents.manager.backends.kaggle import KaggleKernelBackend
        return KaggleKernelBackend(kernel=cfg.kaggle_kernel, kernel_dir=cfg.kaggle_kernel_dir)
    if kind == "ollama":
        from src.agents.manager.backends.ollama import OllamaBackend
        return OllamaBackend()
    raise ValueError(f"Unknown backend: {cfg.backend!r}")


def create_app(cfg: Optional[ManagerConfig] = None,
               audit: Optional[AgentAudit] = None) -> FastAPI:
    cfg = cfg or ManagerConfig()
    audit = audit or AgentAudit("manager")
    audit.manager_started({"backend": cfg.backend, "roles": cfg.roles})
    state = ManagerState()
    backend = _pick_backend(cfg)
    orch = Orchestrator(cfg, state, backend)
    metrics = Metrics()

    # Seed the state from a static runner URL if operator provided one.
    if cfg.runner_static_url:
        # No await here — startup event does it properly.
        state.runner_url = cfg.runner_static_url

    app = FastAPI(title="KAE GPU Runner Manager", version="0.1.0")

    # ---- auth ----
    def _require_kae_token(request: Request,
                           authorization: Optional[str] = Header(default=None)) -> None:
        if not cfg.kae_token:
            return  # no token configured — dev mode
        if not authorization or not authorization.startswith("Bearer "):
            metrics.auth_fail_total += 1
            audit.auth_failed(request.url.path, "missing")
            raise HTTPException(401, "Missing Bearer token")
        presented = authorization.removeprefix("Bearer ").strip()
        if not hmac.compare_digest(presented.encode(), cfg.kae_token.encode()):
            metrics.auth_fail_total += 1
            audit.auth_failed(request.url.path, "bad_token")
            raise HTTPException(401, "Bad Bearer token")

    def _require_announce_secret(secret: str) -> None:
        # Announce uses the Runner-side token as the shared secret so the Runner
        # can prove it's ours (RFC 0022 §5.2 push-announce).
        if not cfg.runner_token:
            return
        if not hmac.compare_digest(secret.encode(), cfg.runner_token.encode()):
            metrics.auth_fail_total += 1
            audit.auth_failed("/runner/announce", "bad_secret")
            raise HTTPException(401, "Bad announce secret")

    # In-flight counter behaves as both queue depth and back-pressure gate.
    # Guarded by an asyncio.Lock to survive concurrent /infer calls.
    import asyncio as _asyncio
    inflight_lock = _asyncio.Lock()
    inflight_state = {"n": 0}
    # Order within the queue is decided here, not by arrival (RFC 0022 §5.6).
    scheduler = Scheduler(concurrency=cfg.concurrency,
                          aging_seconds=cfg.aging_seconds)

    async def _queue_depth() -> int:
        return inflight_state["n"]

    # ---- endpoints ----
    @app.get("/health")
    async def health() -> dict:
        return {
            "status": "ok",
            "kind": "managed",
            "tasks": cfg.roles,
            "runner": state.status.value,
            "runner_url": state.runner_url,
            "queue_depth": await _queue_depth(),
        }

    @app.get("/metrics", response_class=PlainTextResponse)
    async def metrics_endpoint() -> str:
        return render(metrics, state.snapshot_gpu_seconds(), await _queue_depth())

    # Rate-limit + idempotency scratch space for /runner/announce.
    announce_state = {"last_ts": 0.0}
    announce_lock = _asyncio.Lock()

    @app.post("/runner/announce")
    async def announce(body: AnnounceRequest) -> dict:
        try:
            _require_announce_secret(body.secret)
        except HTTPException:
            metrics.announce_rejected_total += 1
            raise

        # 1. Validate the URL — public scheme + host, no loopback in prod.
        try:
            url = await _asyncio.to_thread(
                validate_runner_url, body.url, allow_local=cfg.announce_allow_local
            )
        except AnnounceUrlError as e:
            metrics.announce_rejected_total += 1
            raise HTTPException(400, f"bad url: {e}") from e

        # 2. Rate-limit — one accepted announce per `announce_min_interval` sec.
        #    Idempotent same-URL announces bypass the limit (Runner may retry).
        now = time.time()
        async with announce_lock:
            same = url == state.runner_url
            since = now - announce_state["last_ts"]
            if not same and since < cfg.announce_min_interval:
                metrics.announce_rejected_total += 1
                raise HTTPException(
                    429, "announce too frequent",
                    headers={"Retry-After": str(cfg.announce_min_interval)},
                )
            announce_state["last_ts"] = now

            if same and state.status in (RunnerStatus.UP, RunnerStatus.WARMING):
                # Nothing to do — Runner re-announcing the same URL after retry.
                metrics.announce_total += 1
                audit.runner_announced(url, status="unchanged")
                return {"status": "unchanged", "url": url}

            replaced = state.runner_url if state.runner_url and state.runner_url != url else None
            await state.announce_runner(url)
            if replaced is not None:
                await state.set_status(RunnerStatus.WARMING)

        # 3. Optimistic single probe so status flips warming → up quickly.
        probed_url = url
        cli = orch.client()
        if cli:
            try:
                is_ready = await cli.ready(timeout=3.0)
            except Exception:
                is_ready = False
            async with state.lock:
                if state.runner_url == probed_url:
                    state._set_status_locked(RunnerStatus.UP if is_ready else RunnerStatus.WARMING)
        metrics.announce_total += 1
        audit.runner_announced(url, status=state.status.value, replaced=replaced)
        log.info("Runner announced at %s (status=%s)", url, state.status.value)
        return {"status": "accepted", "url": url}

    async def _run_infer(task: str, image_png: Optional[bytes],
                         prompt: Optional[str],
                         priority: Optional[int] = None) -> str:
        klass = clamp_priority(task, priority)

        # Bulk has its own slice of the weekly quota (RFC 0022 §7.2). Running
        # out stops translation and never OCR: a page with no text at all is
        # worse than a page left untranslated.
        if klass >= Priority.BULK and cfg.bulk_budget_minutes > 0:
            metrics.roll_bulk_window()
            if metrics.bulk_seconds_used >= cfg.bulk_budget_minutes * 60:
                metrics.bulk_rejected_total += 1
                raise HTTPException(
                    429,
                    "bulk GPU budget exhausted; run this on the edge cluster",
                    headers={"Retry-After": "3600"},
                )

        # Back-pressure: bail early if we're already at capacity. This bounds
        # the queue itself; the scheduler below decides the order within it.
        async with inflight_lock:
            if inflight_state["n"] >= cfg.max_queue:
                raise HTTPException(429, "Manager queue is full; retry later",
                                    headers={"Retry-After": "10"})
            inflight_state["n"] += 1
            metrics.observe_queue(inflight_state["n"])

        queued_at = time.time()
        acquired = False
        infer_started: Optional[float] = None
        t0 = time.time()
        ok = False
        try:
            await scheduler.acquire(klass)
            acquired = True
            metrics.observe_queue_wait(int(klass), time.time() - queued_at)
            client = await orch.ensure_ready()
            infer_started = time.time()
            t0 = infer_started
            text = await client.infer(image_png, task, prompt=prompt,
                                      timeout=cfg.infer_timeout)
            await state.mark_infer_ok()
            ok = True
            return text
        except HTTPException:
            raise
        except TimeoutError as e:
            await orch.note_infer_error(str(e))
            audit.infer_failed(task, f"timeout: {e}")
            raise HTTPException(504, "Runner timeout") from e
        except Exception as e:
            await orch.note_infer_error(str(e))
            audit.infer_failed(task, str(e))
            log.exception("infer failed")
            raise HTTPException(503, "Runner error") from e
        finally:
            if acquired:
                duration = time.time() - t0 if infer_started is not None else 0.0
                if infer_started is not None:
                    metrics.record_infer(task, duration, ok)
                    if klass >= Priority.BULK:
                        metrics.roll_bulk_window()
                        metrics.bulk_seconds_used += duration
                if ok:
                    audit.infer_completed(task,
                                          duration_ms=int(duration * 1000),
                                          bytes_in=len(image_png or b""))
                await _asyncio.shield(scheduler.release(klass))
            async with inflight_lock:
                inflight_state["n"] -= 1

    @app.post("/infer", dependencies=[Depends(_require_kae_token)])
    async def infer(body: InferRequest) -> dict:
        problem = validate_payload(body.task,
                                   has_image=bool(body.image_b64),
                                   has_prompt=bool(body.prompt))
        if problem:
            raise HTTPException(400, problem)
        png = _decode_png(body.image_b64) if body.image_b64 else None
        text = await _run_infer(body.task, png, body.prompt, body.priority)
        return {"text": text}

    @app.post("/ocr", dependencies=[Depends(_require_kae_token)])
    async def ocr(body: OcrRequest) -> dict:
        """Legacy alias for GOT-OCR clients — always uses task='table'."""
        png = _decode_png(body.image_b64)
        text = await _run_infer("table", png, None)
        return {"text": text}

    # Prevent silent failures being swallowed by fastapi default handler.
    @app.exception_handler(Exception)
    async def _unhandled(request: Request, exc: Exception) -> JSONResponse:
        log.exception("unhandled: %s %s", request.method, request.url.path)
        return JSONResponse(status_code=500, content={"detail": "Internal server error"})

    app.state.cfg = cfg
    app.state.manager_state = state
    app.state.orchestrator = orch
    app.state.metrics = metrics
    app.state.audit = audit
    return app
