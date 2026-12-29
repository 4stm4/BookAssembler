"""
ModelPool with LRU eviction by VRAM (RFC 0022 §6).

Registers loaders by task; loads lazily on first /infer for that task; evicts
the least-recently-used loader when a new load would exceed the VRAM budget.

Concurrency: serialized inside the pool — one active inference at a time on
the Runner (`_infer_lock`), and loading under a lock of its own (`_lock`), so
/health etc. stay responsive during long inferences. Concurrent inference on a
single GPU rarely helps and often OOMs; if we ever need it, that's a separate
RFC.
"""

import asyncio
import logging
import time
from typing import Any, Awaitable, Callable, Dict, List, Optional

from src.agents.runner.loaders.base import ModelLoader

log = logging.getLogger(__name__)


class Abandoned(Exception):
    """The caller left while its request waited for its turn."""


class ModelPool:
    def __init__(self, vram_budget_mb: int = 0) -> None:
        self.vram_budget_mb = vram_budget_mb  # 0 → no eviction (dev / tests)
        self._by_task: Dict[str, ModelLoader] = {}       # task → loader
        self._loaders: Dict[str, ModelLoader] = {}       # loader.name → loader
        self._last_used: Dict[str, float] = {}           # loader.name → ts
        self._pinned: Dict[str, int] = {}                # loader.name → active refcount
        self._lock = asyncio.Lock()
        self._infer_lock = asyncio.Lock()

    def register(self, loader: ModelLoader) -> None:
        if loader.name in self._loaders and self._loaders[loader.name] is not loader:
            raise ValueError(f"loader name '{loader.name}' already registered")
        for task in loader.tasks:
            if task in self._by_task and self._by_task[task] is not loader:
                raise ValueError(
                    f"task '{task}' already registered to loader "
                    f"'{self._by_task[task].name}', cannot rebind to '{loader.name}'"
                )
            self._by_task[task] = loader
        self._loaders[loader.name] = loader

    def tasks(self) -> List[str]:
        return sorted(self._by_task.keys())

    def first_task(self) -> str:
        if not self._by_task:
            return "vision"
        return next(iter(self._by_task))

    def loaded_names(self) -> List[str]:
        return sorted(name for name, ldr in self._loaders.items() if ldr.loaded)

    def vram_used_mb(self) -> int:
        return sum(ldr.vram_mb for ldr in self._loaders.values() if ldr.loaded)

    async def ensure_loaded(self, task: str) -> ModelLoader:
        """Return a loaded loader for `task`, loading + evicting as needed."""
        if task not in self._by_task:
            raise KeyError(f"unknown task: {task}")
        loader = self._by_task[task]
        async with self._lock:
            if loader.loaded:
                self._last_used[loader.name] = time.time()
                return loader

            # Make room if a VRAM budget is set.
            if self.vram_budget_mb > 0:
                await self._evict_for(loader)

            log.info("ModelPool: loading %s (vram=%dMB)", loader.name, loader.vram_mb)
            t0 = time.time()
            await loader.load()
            log.info("ModelPool: %s loaded in %.1fs", loader.name, time.time() - t0)
            self._last_used[loader.name] = time.time()
            return loader

    async def _evict_for(self, incoming: ModelLoader) -> None:
        need = incoming.vram_mb
        while self.vram_used_mb() + need > self.vram_budget_mb:
            victim = self._lru_loaded_excluding(incoming.name)
            if victim is None:
                # Nothing to evict but still over budget — allow the load anyway;
                # the loader itself will OOM if it truly can't fit, and that
                # error surfaces properly to the caller.
                return
            log.info("ModelPool: evicting %s to fit %s", victim.name, incoming.name)
            await victim.unload()
            self._last_used.pop(victim.name, None)

    def _lru_loaded_excluding(self, exclude: str) -> Optional[ModelLoader]:
        candidates = [
            (ts, n) for n, ts in self._last_used.items()
            if n != exclude and self._loaders[n].loaded and self._pinned.get(n, 0) == 0
        ]
        if not candidates:
            return None
        candidates.sort()  # oldest first
        return self._loaders[candidates[0][1]]

    async def infer(self, task: str, image_png: Optional[bytes] = None,
                    prompt: Optional[str] = None, *,
                    max_new_tokens: Optional[int] = None,
                    wanted: Optional[Callable[[], Awaitable[bool]]] = None,
                    timeout: int = 120) -> str:
        async with self._infer_lock:
            if wanted is not None and not await wanted():
                raise Abandoned(task)
            loader = await self.ensure_loaded(task)
            self._pinned[loader.name] = self._pinned.get(loader.name, 0) + 1
            extra: Dict[str, Any] = {"max_new_tokens": max_new_tokens} if max_new_tokens else {}
            extra["timeout"] = timeout
            prev_task = getattr(self, "_active_infer", None)
            if prev_task is not None and not prev_task.done():
                self._pinned[loader.name] = max(0, self._pinned.get(loader.name, 1) - 1)
                raise asyncio.TimeoutError(
                    f"Previous inference is still unwinding; refusing concurrent {task}"
                )
            task_coro = asyncio.create_task(
                loader.infer(image_png, task, prompt=prompt, **extra)
            )
            task_coro.add_done_callback(
                lambda t: None if t.cancelled() else t.exception()
            )
            self._active_infer = task_coro
            try:
                result = await asyncio.wait_for(
                    asyncio.shield(task_coro),
                    timeout=timeout + 5,
                )
            except asyncio.TimeoutError:
                log.error("ModelPool: %s inference timed out after %ds", task, timeout)
                raise
            finally:
                self._pinned[loader.name] = max(0, self._pinned.get(loader.name, 1) - 1)
                if task_coro.done():
                    self._active_infer = None
        self._last_used[loader.name] = time.time()
        return result

    async def unload_all(self) -> None:
        async with self._infer_lock:
            async with self._lock:
                for ldr in list(self._loaders.values()):
                    if ldr.loaded:
                        await ldr.unload()
                self._last_used.clear()
