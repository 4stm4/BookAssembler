"""
Runner FastAPI app (RFC 0022 §4.2).

Endpoints:
    GET  /health           # cheap, no model load
    GET  /ready            # 200 once the warmup set is loaded
    POST /infer            # {task, image_b64?, prompt?} → {text} — shared envelope
    POST /vision           # {image_b64, prompt?} → {text} — one route per role
    POST /table            #   (RFC 0022 §4.4): the route implies `task`, so a
    POST /formula          #   caller can never send it to the wrong queue.
    POST /refine           # {prompt} → {text}
    POST /translate        # {prompt} → {text}
    POST /ocr              # legacy alias, task='table'
    POST /shutdown         # graceful stop
    GET  /models           # {task→model, loaded[], vram_used_mb}
"""

import asyncio
import base64
import binascii
from collections import deque
import hmac
import logging
import os
import time
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator, List, Optional

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse, PlainTextResponse
from pydantic import BaseModel, Field

from src.agents.audit import AgentAudit
from src.agents.tasks import validate_payload
from src.agents.runner.announce import announce_to_manager
from src.agents.runner.config import RunnerConfig
from src.agents.runner.idle import run_watchdog
from src.agents.runner.loaders.base import EchoLoader, ModelLoader
from src.agents.runner.metrics import RunnerMetrics, render as render_metrics
from src.agents.runner.pool import Abandoned, ModelPool

log = logging.getLogger(__name__)


class InferRequest(BaseModel):
    """RFC 0022 §4.4: image_b64 is required only by image tasks.

    Text tasks (refine, translate) carry a prompt instead and are served by the
    model already loaded for vision, so they cost no extra VRAM.
    """

    task: str
    image_b64: Optional[str] = None
    prompt: Optional[str] = Field(default=None, max_length=512 * 1024)
    # Longest useful answer; the loader's own ceiling still applies.
    max_new_tokens: Optional[int] = Field(default=None, ge=1)


class OcrRequest(BaseModel):
    image_b64: str = Field(min_length=1)
    ocr_type: Optional[str] = "format"


class ImageTaskRequest(BaseModel):
    """Body for a role-specific image endpoint (vision/table/formula).

    `task` is implied by the route, so callers never pass it — one fewer way
    to send a request to the wrong queue.
    """

    image_b64: str = Field(min_length=1)
    prompt: Optional[str] = Field(default=None, max_length=512 * 1024)
    max_new_tokens: Optional[int] = Field(default=None, ge=1)


class TextTaskRequest(BaseModel):
    """Body for a role-specific text endpoint (refine/translate)."""

    prompt: str = Field(min_length=1, max_length=512 * 1024)
    max_new_tokens: Optional[int] = Field(default=None, ge=1)


_MAX_IMAGE_B64_BYTES = 32 * 1024 * 1024
_DEFAULT_MAX_BODY_BYTES = 48 * 1024 * 1024


def _max_body_bytes() -> int:
    raw = os.environ.get("KAE_RUNNER_MAX_BODY_BYTES")
    if raw is None or not raw.strip():
        return _DEFAULT_MAX_BODY_BYTES
    try:
        value = int(raw)
    except ValueError:
        return _DEFAULT_MAX_BODY_BYTES
    return value if value > 0 else _DEFAULT_MAX_BODY_BYTES


class _BodyLimitMiddleware:
    """Reject oversized HTTP bodies before FastAPI buffers them into RAM."""

    def __init__(self, app: Any, max_bytes: int) -> None:
        self.app = app
        self.max_bytes = max_bytes

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope.get("type") != "http" or scope.get("method") not in {"POST", "PUT", "PATCH"}:
            await self.app(scope, receive, send)
            return
        for key, value in scope.get("headers") or ():
            if key.lower() == b"content-length":
                try:
                    content_length = int(value.decode("ascii").strip())
                except (UnicodeDecodeError, ValueError):
                    resp = JSONResponse({"detail": "Invalid Content-Length"}, status_code=400)
                    await resp(scope, receive, send)
                    return
                if content_length < 0:
                    resp = JSONResponse({"detail": "Invalid Content-Length"}, status_code=400)
                    await resp(scope, receive, send)
                    return
                if content_length > self.max_bytes:
                    resp = JSONResponse({"detail": "Request body exceeds maximum allowed size"}, status_code=413)
                    await resp(scope, receive, send)
                    return
                break
        buffered: deque[dict[str, Any]] = deque()
        total = 0
        while True:
            message = await receive()
            if message.get("type") != "http.request":
                buffered.append(message)
                break
            body = message.get("body") or b""
            total += len(body)
            if total > self.max_bytes:
                resp = JSONResponse({"detail": "Request body exceeds maximum allowed size"}, status_code=413)
                await resp(scope, receive, send)
                return
            buffered.append(message)
            if not message.get("more_body"):
                break

        async def replay() -> dict[str, Any]:
            if buffered:
                return buffered.popleft()
            return await receive()

        await self.app(scope, replay, send)


def _decode_png(b64: str) -> bytes:
    if len(b64) > _MAX_IMAGE_B64_BYTES:
        raise HTTPException(413, "image_b64 exceeds maximum allowed size")
    try:
        return base64.b64decode(b64, validate=True)
    except binascii.Error as e:
        raise HTTPException(400, f"image_b64 is not valid base64: {e}") from e


def create_app(cfg: Optional[RunnerConfig] = None,
               loaders: Optional[List[ModelLoader]] = None,
               audit: Optional[AgentAudit] = None) -> FastAPI:
    """Build a Runner app.

    `loaders` — the real loaders (Qwen2.5-VL, GOT-OCR, ...). If None, an
    EchoLoader is registered so tests and dev-mode notebooks work without a GPU.
    """
    cfg = cfg or RunnerConfig()
    audit = audit or AgentAudit("runner")
    metrics = RunnerMetrics()
    pool = ModelPool(vram_budget_mb=cfg.vram_budget_mb)
    for ldr in (loaders or [EchoLoader()]):
        pool.register(ldr)

    state = {"last_request_at": time.time(), "in_flight": 0, "ready": False}

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        warmup = list(cfg.warmup_tasks)
        if not warmup:
            warmup = [pool.first_task()]
        audit.runner_started(warmup=warmup)
        for task in warmup:
            try:
                loader = await pool.ensure_loaded(task)
                metrics.model_loads_total += 1
                audit.model_loaded(loader.name, loader.vram_mb)
            except Exception as e:
                log.exception("warmup of task %r failed", task)
                audit.runner_error(f"warmup {task}: {e}")
        state["ready"] = True

        # Push discovery (RFC 0022 §5.2) and idle self-shutdown (RFC 0022 §9.4).
        # Hold strong references so GC cannot cancel them and shut down cleanly.
        bg_tasks: set[asyncio.Task[Any]] = set()
        if cfg.manager_url and cfg.public_url:
            t_announce = asyncio.create_task(announce_to_manager(
                cfg.manager_url, cfg.public_url, cfg.token))
            bg_tasks.add(t_announce)
            t_announce.add_done_callback(bg_tasks.discard)

        t_watch = asyncio.create_task(run_watchdog(
            cfg.idle_timeout,
            get_last_request_ts=lambda: state["last_request_at"],
            is_busy=lambda: state["in_flight"] > 0,
        ))
        bg_tasks.add(t_watch)
        t_watch.add_done_callback(bg_tasks.discard)
        try:
            yield
        finally:
            for t in list(bg_tasks):
                t.cancel()
            if bg_tasks:
                await asyncio.gather(*bg_tasks, return_exceptions=True)

    app = FastAPI(title="KAE GPU Runner", version="0.1.0", lifespan=lifespan)
    app.add_middleware(_BodyLimitMiddleware, max_bytes=_max_body_bytes())

    def _require_token(authorization: Optional[str] = Header(default=None)) -> None:
        if not cfg.token:
            return
        if not authorization or not authorization.startswith("Bearer "):
            raise HTTPException(401, "Missing Bearer token")
        if not hmac.compare_digest(
            authorization.removeprefix("Bearer ").strip().encode("utf-8"),
            cfg.token.encode("utf-8"),
        ):
            raise HTTPException(401, "Bad Bearer token")

    def _bump() -> None:
        state["last_request_at"] = time.time()

    @app.get("/health")
    async def health() -> dict:
        return {
            "status": "ok",
            "kind": "runner",
            "tasks": pool.tasks(),
            "models_loaded": pool.loaded_names(),
            "vram_used_mb": pool.vram_used_mb(),
            "ready": state["ready"],
        }

    @app.get("/ready")
    async def ready() -> dict:
        if not state["ready"]:
            raise HTTPException(503, "warming up")
        return {"ready": True}

    @app.get("/models")
    async def models() -> dict:
        return {
            "tasks": {task: pool._by_task[task].name for task in pool.tasks()},
            "loaded": pool.loaded_names(),
            "vram_used_mb": pool.vram_used_mb(),
            "vram_budget_mb": pool.vram_budget_mb,
        }

    @app.get("/metrics", response_class=PlainTextResponse)
    async def metrics_endpoint() -> str:
        return render_metrics(metrics, pool.loaded_names(), pool.vram_used_mb())

    async def _do_infer(task: str, png: Optional[bytes],
                        prompt: Optional[str],
                        max_new_tokens: Optional[int] = None,
                        wanted: Optional[Any] = None) -> str:
        state["in_flight"] += 1
        t0 = time.time()
        ok = False
        abandoned = False
        try:
            _bump()
            text = await pool.infer(task, png, prompt=prompt,
                                    max_new_tokens=max_new_tokens, wanted=wanted,
                                    timeout=cfg.infer_timeout)
            _bump()
            ok = True
            return text
        except KeyError as e:
            raise HTTPException(400, str(e)) from e
        except (asyncio.TimeoutError, TimeoutError):
            raise HTTPException(504, f"inference timed out after {cfg.infer_timeout}s")
        except Abandoned as e:
            abandoned = True
            raise HTTPException(499, "client left before its turn") from e
        finally:
            if not abandoned:
                metrics.record_infer(task, time.time() - t0, ok)
            state["in_flight"] -= 1

    @app.post("/infer", dependencies=[Depends(_require_token)])
    async def infer(body: InferRequest, request: Request) -> dict:
        problem = validate_payload(
            body.task,
            has_image=bool(body.image_b64),
            has_prompt=bool(body.prompt),
        )
        if problem:
            # 400, not a best-effort run: half a request produces a plausible
            # answer to the wrong question and burns a GPU slot doing it.
            raise HTTPException(400, problem)
        png = _decode_png(body.image_b64) if body.image_b64 else None

        async def wanted() -> bool:
            return not await request.is_disconnected()

        text = await _do_infer(body.task, png, body.prompt,
                               max_new_tokens=body.max_new_tokens, wanted=wanted)
        return {"text": text}

    @app.post("/ocr", dependencies=[Depends(_require_token)])
    async def ocr(body: OcrRequest, request: Request) -> dict:
        png = _decode_png(body.image_b64)

        async def wanted() -> bool:
            return not await request.is_disconnected()

        text = await _do_infer("table", png, None, wanted=wanted)
        return {"text": text}

    def _image_endpoint(task: str):
        async def handler(body: ImageTaskRequest, request: Request) -> dict:
            png = _decode_png(body.image_b64)

            async def wanted() -> bool:
                return not await request.is_disconnected()

            text = await _do_infer(task, png, body.prompt,
                                   max_new_tokens=body.max_new_tokens, wanted=wanted)
            return {"text": text}
        return handler

    def _text_endpoint(task: str):
        async def handler(body: TextTaskRequest, request: Request) -> dict:
            async def wanted() -> bool:
                return not await request.is_disconnected()

            text = await _do_infer(task, None, body.prompt,
                                   max_new_tokens=body.max_new_tokens, wanted=wanted)
            return {"text": text}
        return handler

    # One named route per role (RFC 0022 §4.4): a client that only ever does
    # vision classification calls /vision and never has to know the shared
    # /infer envelope exists, and a typo in `task` can no longer route a
    # request to the wrong queue — the route itself is the task.
    for _task in ("vision", "table", "formula"):
        app.post(f"/{_task}", dependencies=[Depends(_require_token)])(
            _image_endpoint(_task)
        )
    for _task in ("refine", "translate"):
        app.post(f"/{_task}", dependencies=[Depends(_require_token)])(
            _text_endpoint(_task)
        )

    @app.post("/shutdown", dependencies=[Depends(_require_token)])
    async def shutdown() -> dict:
        log.warning("Shutdown requested — exiting in 200ms")
        asyncio.get_running_loop().call_later(0.2, lambda: os._exit(0))
        return {"status": "stopping"}

    @app.exception_handler(Exception)
    async def _unhandled(request: Request, exc: Exception) -> JSONResponse:
        log.exception("unhandled: %s %s", request.method, request.url.path)
        return JSONResponse(status_code=500, content={"detail": "Internal server error"})

    app.state.cfg = cfg
    app.state.pool = pool
    app.state.runner_state = state
    app.state.audit = audit
    app.state.metrics = metrics
    return app
