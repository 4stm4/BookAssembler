"""
Runner configuration (RFC 0022 §6).

All fields env-driven so the Kaggle notebook only needs `python -m
src.agents.runner`; overrides go in the shell/notebook cell.
"""

import os
from dataclasses import dataclass, field
from typing import List


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except ValueError:
        return default


def _env_list(name: str, default: List[str]) -> List[str]:
    v = os.environ.get(name)
    return [s.strip() for s in v.split(",") if s.strip()] if v else list(default)


@dataclass(frozen=True)
class RunnerConfig:
    host: str = field(default_factory=lambda: os.environ.get("KAE_RUNNER_HOST", "127.0.0.1"))
    port: int = field(default_factory=lambda: _env_int("KAE_RUNNER_PORT", 5005))

    # Shared secret with Manager (Bearer) — protects the public tunnel.
    token: str = field(default_factory=lambda: os.environ.get("KAE_RUNNER_TOKEN", ""))

    # Manager to which we PUSH our URL at startup (RFC 0022 §5.2).
    manager_url: str = field(default_factory=lambda: os.environ.get("KAE_MANAGER_URL", ""))
    # Our own public URL (cloudflared or similar); passed by the notebook once known.
    public_url: str = field(default_factory=lambda: os.environ.get("KAE_RUNNER_PUBLIC_URL", ""))

    # Which task loaders to prewarm so /ready flips quickly (see loaders/).
    warmup_tasks: List[str] = field(default_factory=lambda: _env_list(
        "KAE_RUNNER_WARMUP_TASKS", [],
    ))

    # Idle shutdown (RFC 0022 §5.4). Set to 0 to disable (dev only — INVARIANT §9.4).
    idle_timeout: int = field(default_factory=lambda: _env_int("KAE_RUNNER_IDLE_TIMEOUT", 900))

    # LRU model pool budget in MB; 0 → auto (detect free VRAM on start).
    vram_budget_mb: int = field(default_factory=lambda: _env_int("KAE_RUNNER_VRAM_BUDGET_MB", 0))

    # Hard timeout on a single model.generate() call (seconds).  A VL decode
    # that starts repeating itself can run for minutes without producing a
    # useful answer; killing it frees the infer lock for the next request.
    infer_timeout: int = field(default_factory=lambda: _env_int("KAE_RUNNER_INFER_TIMEOUT", 120))

    # Which loaders to register at startup. Comma-separated slugs, resolved
    # against src.agents.runner.loaders.LOADER_REGISTRY. Empty → EchoLoader
    # (dev / no-GPU / tests).
    loaders: List[str] = field(default_factory=lambda: _env_list(
        "KAE_RUNNER_LOADERS", [],
    ))
