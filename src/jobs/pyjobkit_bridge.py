"""
PyJobKit Bridge Module for Knowledge Assembly Engine (KAE).

Integrates pyjobkit 1.0.x background task execution engine with FastAPI REST,
SSE, and WebSocket endpoints:
- Persistent SQLite queue via SQLBackend + aiosqlite (with MemoryBackend fallback
  for lightweight unit tests).
- Concurrent Worker with lease heartbeats, JitteredExponentialBackoff retries,
  idempotency keys, priorities, timeouts, and cancellation propagation.
- Reactive event streaming for job_started, job_progress, job_completed, job_failed.
"""

import asyncio
from datetime import datetime, timezone
import inspect
import logging
import os
from typing import Any, Callable, Coroutine, Dict, Iterable, List, Optional, Set
from uuid import UUID

import pyjobkit
from pyjobkit import (
    Engine,
    ExecContext,
    Executor,
    JitteredExponentialBackoff,
    MemoryBackend,
    RetryPolicy,
    Worker,
)
from pyjobkit.events import LocalEventBus

log = logging.getLogger(__name__)

# Per-listener SSE/WS backlog cap. A stream that stops draining (client gone,
# network stall) drops its oldest events instead of growing without bound.
_LISTENER_QUEUE_MAXSIZE = 2048

JobHandlerCallable = Callable[[str, Dict[str, Any], ExecContext], Coroutine[Any, Any, Dict[str, Any]]]


def _json_safe(value: Any) -> Any:
    if isinstance(value, UUID):
        return str(value)
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if hasattr(value, "value"):  # Enum
        return value.value
    return value


class KAEGenericExecutor(Executor):
    """Generic PyJobKit Executor wrapper for KAE tasks."""

    def __init__(self, kind_name: str, bridge: "PyJobKitBridge") -> None:
        self.kind = kind_name
        self.bridge = bridge

    async def run(self, *, job_id: UUID, payload: dict[str, Any], ctx: ExecContext) -> dict[str, Any]:
        str_id = str(job_id)
        doc_job_id = str(payload.get("job_id") or str_id)
        safe_payload = {
            k: _json_safe(v) for k, v in payload.items() if k != "file_path"
        }
        token = self.bridge._mark_active(str_id, self.kind, doc_job_id)

        try:
            self.bridge._subscribe_progress(str_id, self.kind, doc_job_id, safe_payload)
            if await ctx.is_cancelled():
                await self.bridge.publish_event({
                    "event": "job_cancelled",
                    "job_id": doc_job_id,
                    "task_id": str_id,
                    "job_type": self.kind,
                    "payload": safe_payload,
                    "progress": 0.0,
                    "status": "CANCELLED",
                    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                })
                return {"status": "cancelled"}
            await self.bridge.publish_event({
                "event": "job_started",
                "job_id": doc_job_id,
                "task_id": str_id,
                "job_type": self.kind,
                "payload": safe_payload,
                "progress": 0.0,
                "status": "RUNNING",
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            })
            handler = self.bridge.get_handler(self.kind)
            if handler is not None:
                result = await handler(str_id, payload, ctx)
            else:
                await ctx.set_progress(0.5, message=f"Processing {self.kind} job...")
                await asyncio.sleep(0.05)
                await ctx.set_progress(1.0, message="Job execution finished")
                result = {"status": "SUCCESS", "job_id": str_id, "kind": self.kind, "payload": safe_payload}

            if await ctx.is_cancelled():
                await self.bridge.publish_event({
                    "event": "job_cancelled",
                    "job_id": doc_job_id,
                    "task_id": str_id,
                    "job_type": self.kind,
                    "payload": safe_payload,
                    "progress": 0.0,
                    "status": "CANCELLED",
                    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                })
                return result
            await self.bridge.publish_event({
                "event": "job_completed",
                "job_id": doc_job_id,
                "task_id": str_id,
                "job_type": self.kind,
                "payload": safe_payload,
                "progress": 1.0,
                "status": "COMPLETED",
                "result": _json_safe(result),
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            })
            return result

        except Exception as exc:
            await self.bridge.publish_event({
                "event": "job_failed",
                "job_id": doc_job_id,
                "task_id": str_id,
                "job_type": self.kind,
                "payload": safe_payload,
                "progress": 0.0,
                "status": "FAILED",
                "error": str(exc),
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            })
            raise
        finally:
            if self.bridge._clear_active(str_id, token):
                self.bridge._drop_job_subscription(str_id)


class PyJobKitBridge:
    """
    Reactive Bridge connecting PyJobKit background worker engine to FastAPI REST/SSE/WS endpoints.

    When ``db_path`` is supplied (e.g. ``<KAE_DATA_DIR>/pyjobkit.db``), uses
    ``pyjobkit.backends.sql.SQLBackend`` backed by ``sqlite+aiosqlite`` so job
    history and queued tasks persist across restarts. Otherwise uses
    ``MemoryBackend`` (ideal for fast isolated unit tests).
    """

    def __init__(
        self,
        *,
        db_path: Optional[str] = None,
        max_concurrency: Optional[int] = None,
        poll_interval: Optional[float] = None,
        lease_ttl: int = 60,
    ) -> None:
        self.db_path = db_path
        self._sql_engine: Any = None
        self._schema_ready = False
        self.event_bus = LocalEventBus()
        self.backend_kind = "memory"

        if db_path:
            try:
                from pyjobkit.backends.sql import SQLBackend
                from sqlalchemy.engine import URL
                from sqlalchemy.ext.asyncio import create_async_engine

                parent = os.path.dirname(os.path.abspath(db_path))
                if parent:
                    os.makedirs(parent, exist_ok=True)
                self._sql_engine = create_async_engine(
                    URL.create("sqlite+aiosqlite", database=os.path.abspath(db_path)),
                    future=True,
                )
                self.backend: Any = SQLBackend(
                    self._sql_engine,
                    prefer_pg_skip_locked=False,
                    lease_ttl_s=lease_ttl,
                )
                self.backend_kind = "sqlite"
            except Exception as exc:
                log.warning("PyJobKit SQLBackend unavailable (%s); falling back to MemoryBackend", exc)
                self._sql_engine = None
                self.backend = MemoryBackend(lease_ttl_s=lease_ttl)
                self.backend_kind = "memory"
        else:
            self.backend = MemoryBackend(lease_ttl_s=lease_ttl)

        env_conc = os.environ.get("KAE_PYJOBKIT_CONCURRENCY", "4")
        try:
            default_conc = int(env_conc)
        except ValueError:
            default_conc = 4
        self.max_concurrency = max(
            1,
            max_concurrency if max_concurrency is not None else default_conc,
        )
        effective_poll = (
            poll_interval
            if poll_interval is not None
            else (0.1 if self.backend_kind == "sqlite" else 0.02)
        )
        self.retry_policy = JitteredExponentialBackoff(
            base=2.0, factor=2.0, max_delay_s=60.0, jitter=0.2
        )
        self.engine = Engine(
            backend=self.backend,
            executors=[],
            event_bus=self.event_bus,
            default_max_attempts=3,
        )
        worker_params = inspect.signature(Worker.__init__).parameters
        worker_kwargs: Dict[str, Any] = {
            "max_concurrency": self.max_concurrency,
            "poll_interval": effective_poll,
        }
        for key, val in (
            ("lease_ttl", lease_ttl),
            ("heartbeat_interval_s", max(5, lease_ttl // 4)),
            ("watch_leases", True),
            ("stop_timeout", 15.0),
            ("retry_policy", self.retry_policy),
        ):
            if key in worker_params:
                worker_kwargs[key] = val
        self._worker_kwargs = worker_kwargs
        self.worker = Worker(self.engine, **worker_kwargs)
        self._worker_started_once = False
        self._worker_task: Optional[asyncio.Task[None]] = None
        self._init_lock = asyncio.Lock()
        self._handlers: Dict[str, JobHandlerCallable] = {}
        self._active_tasks: Dict[str, Dict[str, Any]] = {}
        self._active_tokens: Dict[str, object] = {}

        # Event queues for global stream (SSE) and specific job streams (WS)
        self._global_listeners: Set[asyncio.Queue[Dict[str, Any]]] = set()
        self._job_listeners: Dict[str, Set[asyncio.Queue[Dict[str, Any]]]] = {}

    async def init(self) -> None:
        """Initialize persistent SQLite schema and reap expired leases on startup."""
        if self._schema_ready:
            return
        async with self._init_lock:
            if self._schema_ready:
                return
            if self._sql_engine is not None:
                from pyjobkit.backends.sql import metadata as sql_metadata

                async with self._sql_engine.begin() as conn:
                    await conn.run_sync(sql_metadata.create_all)
                self._schema_ready = True
                try:
                    reaped = await self.engine.reap_expired()
                    if reaped:
                        log.info("PyJobKit reaped %s expired lease(s) on startup", reaped)
                except Exception:
                    log.debug("PyJobKit startup reap_expired skipped", exc_info=True)
            else:
                self._schema_ready = True

    def start_worker(self) -> None:
        """Start background PyJobKit worker if not already running."""
        if self._worker_task is None or self._worker_task.done():
            if self._worker_started_once:
                self.worker = Worker(self.engine, **self._worker_kwargs)
            self._worker_started_once = True

            async def _run_worker() -> None:
                await self.init()
                await self.worker.run()

            self._worker_task = asyncio.create_task(_run_worker())

    async def stop_worker(self) -> None:
        """Stop background PyJobKit worker and release backend resources cleanly."""
        if self.worker is not None:
            self.worker.request_stop()
            if self._worker_task is not None:
                stop_wait = float(self._worker_kwargs.get("stop_timeout", 15.0)) + 2.0
                try:
                    await asyncio.wait_for(self._worker_task, timeout=stop_wait)
                except (asyncio.TimeoutError, asyncio.CancelledError):
                    self._worker_task.cancel()
                    try:
                        await self._worker_task
                    except BaseException:
                        pass
                self._worker_task = None
        if self._sql_engine is not None:
            try:
                await self._sql_engine.dispose()
            except Exception as exc:
                log.debug("Job database engine could not be closed (%s)", type(exc).__name__)

    def register_handler(self, job_type: str, handler: JobHandlerCallable) -> None:
        """Register a custom async handler and its PyJobKit Executor for job_type."""
        self._handlers[job_type] = handler
        if self.engine.executor_for(job_type) is None:
            self.engine.register_executor(KAEGenericExecutor(kind_name=job_type, bridge=self))

    def get_handler(self, job_type: str) -> Optional[JobHandlerCallable]:
        return self._handlers.get(job_type)

    def _mark_active(self, task_id: str, kind: str, doc_job_id: str) -> object:
        token = object()
        self._active_tokens[task_id] = token
        self._active_tasks[task_id] = {
            "task_id": task_id,
            "kind": kind,
            "doc_job_id": doc_job_id,
            "started_at": datetime.now(timezone.utc).isoformat(),
        }
        return token

    def _clear_active(self, task_id: str, token: Optional[object] = None) -> bool:
        if token is not None and self._active_tokens.get(task_id) is not token:
            return False
        self._active_tokens.pop(task_id, None)
        self._active_tasks.pop(task_id, None)
        return True

    async def submit_kae_job(
        self,
        job_type: str,
        payload: Dict[str, Any],
        *,
        priority: int = 100,
        max_attempts: Optional[int] = None,
        idempotency_key: Optional[str] = None,
        timeout_s: Optional[int] = None,
        retry_policy: Optional[RetryPolicy] = None,
        tags: Optional[Iterable[str]] = None,
    ) -> str:
        """Enqueue a job into PyJobKit engine and return its assigned task UUID."""
        await self.init()

        if self.engine.executor_for(job_type) is None:
            self.engine.register_executor(KAEGenericExecutor(kind_name=job_type, bridge=self))

        self.start_worker()

        job_uuid = await self.engine.enqueue(
            kind=job_type,
            payload=payload,
            priority=priority,
            max_attempts=max_attempts,
            idempotency_key=idempotency_key,
            timeout_s=timeout_s,
            retry_policy=retry_policy,
            tags=list(tags) if tags is not None else None,
        )
        return str(job_uuid)

    def _subscribe_progress(
        self, task_id: str, job_type: str, doc_job_id: str, payload: Dict[str, Any],
    ) -> None:
        async def on_progress(event_payload: Dict[str, Any]) -> None:
            val = float(event_payload.get("value", 0.0))
            msg = str(event_payload.get("message") or "")
            await self.publish_event({
                "event": "job_progress",
                "job_id": doc_job_id,
                "task_id": task_id,
                "job_type": job_type,
                "stage": msg or job_type,
                "payload": payload,
                "progress": val,
                "status": "RUNNING",
                "data": event_payload,
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            })

        self.event_bus.subscribe(f"job.{task_id}.progress", on_progress)

    async def cancel_job(self, task_id: str) -> bool:
        """Request cancellation of a queued or running PyJobKit job."""
        info = await self.get_job_info(task_id)
        if info is None:
            return False
        status = str(info.get("status", "")).lower()
        if status in ("success", "successful", "completed", "failed", "cancelled", "canceled"):
            return False
        await self.engine.cancel(UUID(task_id))
        return True

    async def get_job_info(self, task_id: str) -> Optional[Dict[str, Any]]:
        """Retrieve a JSON-safe snapshot of a PyJobKit job record."""
        await self.init()
        try:
            uid = UUID(task_id)
        except ValueError:
            return None
        try:
            rec = await self.engine.get(uid)
        except KeyError:
            return None
        if rec is None:
            return None
        if isinstance(rec, dict):
            return _json_safe(rec)
        out: Dict[str, Any] = {}
        for attr in (
            "id", "kind", "status", "priority", "attempts", "max_attempts",
            "payload", "result", "error", "created_at", "started_at",
            "finished_at", "scheduled_for", "cancel_requested", "timeout_s",
            "idempotency_key",
        ):
            if hasattr(rec, attr):
                out[attr] = _json_safe(getattr(rec, attr))
        return out

    async def pending_jobs(self, *kinds: str) -> List[Dict[str, Any]]:
        """Read resumable SQLite jobs before the worker starts claiming them."""
        if self._sql_engine is None:
            return []
        from pyjobkit.backends.sql.schema import JobTasks
        from sqlalchemy import select

        await self.init()
        query = (
            select(
                JobTasks.c.id, JobTasks.c.kind, JobTasks.c.status,
                JobTasks.c.payload, JobTasks.c.created_at,
            )
            .where(JobTasks.c.kind.in_(kinds), JobTasks.c.status.in_(("queued", "running")))
            .order_by(JobTasks.c.created_at)
        )
        async with self._sql_engine.connect() as conn:
            return [_json_safe(dict(row)) for row in (await conn.execute(query)).mappings()]

    async def queue_stats(self) -> Dict[str, Any]:
        """Return live PyJobKit engine, backend, worker, and queue metrics."""
        await self.init()
        try:
            depth = await self.engine.queue_depth()
        except Exception:
            depth = 0
        return {
            "pyjobkit_version": getattr(pyjobkit, "__version__", "unknown"),
            "backend": self.backend_kind,
            "db_path": self.db_path if self.backend_kind == "sqlite" else None,
            "worker_running": bool(self._worker_task and not self._worker_task.done()),
            "max_concurrency": self.max_concurrency,
            "queue_depth": int(depth),
            "registered_handlers": sorted(self._handlers.keys()),
            "active_tasks": list(self._active_tasks.values()),
        }

    def _drop_job_subscription(self, job_id: str) -> None:
        """Remove per-job progress subscription so completed jobs don't leak memory."""
        try:
            self.event_bus._subs.pop(f"job.{job_id}.progress", None)
        except AttributeError:
            pass

    @staticmethod
    def _offer(queue: "asyncio.Queue[Dict[str, Any]]", event: Dict[str, Any]) -> None:
        """Enqueue without ever blocking a publisher on a slow/dead listener."""
        try:
            queue.put_nowait(event)
        except asyncio.QueueFull:
            try:
                queue.get_nowait()
                queue.put_nowait(event)
            except (asyncio.QueueEmpty, asyncio.QueueFull):
                pass

    async def publish_event(self, event: Dict[str, Any]) -> None:
        """Broadcast job event to SSE global stream and specific WS job streams."""
        for queue in list(self._global_listeners):
            self._offer(queue, event)

        job_id = str(event.get("job_id", ""))
        if job_id in self._job_listeners:
            for queue in list(self._job_listeners[job_id]):
                self._offer(queue, event)

    def subscribe_global_events(self) -> asyncio.Queue[Dict[str, Any]]:
        q: asyncio.Queue[Dict[str, Any]] = asyncio.Queue(maxsize=_LISTENER_QUEUE_MAXSIZE)
        self._global_listeners.add(q)
        return q

    def unsubscribe_global_events(self, q: asyncio.Queue[Dict[str, Any]]) -> None:
        self._global_listeners.discard(q)

    def subscribe_job_events(self, job_id: str) -> asyncio.Queue[Dict[str, Any]]:
        q: asyncio.Queue[Dict[str, Any]] = asyncio.Queue(maxsize=_LISTENER_QUEUE_MAXSIZE)
        self._job_listeners.setdefault(job_id, set()).add(q)
        return q

    def unsubscribe_job_events(self, job_id: str, q: asyncio.Queue[Dict[str, Any]]) -> None:
        if job_id in self._job_listeners:
            self._job_listeners[job_id].discard(q)
            if not self._job_listeners[job_id]:
                del self._job_listeners[job_id]
