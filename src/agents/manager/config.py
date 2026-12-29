"""
Manager configuration (env-driven, RFC 0022 §5.4/§4.3).

All timeouts are seconds; defaults are safe for Kaggle free-tier T4 lifecycles.
"""

import os
from dataclasses import dataclass, field
from typing import List


def _env_int(name: str, default: int) -> int:
    v = os.environ.get(name)
    try:
        return int(v) if v is not None else default
    except ValueError:
        return default


def _env_list(name: str, default: List[str]) -> List[str]:
    v = os.environ.get(name)
    return [s.strip() for s in v.split(",") if s.strip()] if v else list(default)


@dataclass(frozen=True)
class ManagerConfig:
    # Public endpoint
    host: str = field(default_factory=lambda: os.environ.get("KAE_MANAGER_HOST", "127.0.0.1"))
    port: int = field(default_factory=lambda: _env_int("KAE_MANAGER_PORT", 8080))

    # Auth (Bearer token)
    kae_token: str = field(default_factory=lambda: os.environ.get("KAE_MANAGER_TOKEN", ""))       # KAE → Manager
    runner_token: str = field(default_factory=lambda: os.environ.get("KAE_RUNNER_TOKEN", ""))     # Manager → Runner

    # Backend to (re)start the runner. Options: "kaggle" | "gh_actions" | "local" | "manual".
    # "manual": Manager never starts a runner itself; it just waits for /runner/announce.
    backend: str = field(default_factory=lambda: os.environ.get("KAE_MANAGER_BACKEND", "manual"))

    # Static Runner URL (if backend="manual" and no announce yet, we still probe this URL).
    runner_static_url: str = field(default_factory=lambda: os.environ.get("KAE_RUNNER_URL", ""))

    # Timeouts (RFC 0022 §5.3, §4.1)
    warmup_timeout: int = field(default_factory=lambda: _env_int("KAE_MANAGER_WARMUP_TIMEOUT", 180))      # /ready wait
    infer_timeout: int = field(default_factory=lambda: _env_int("KAE_MANAGER_INFER_TIMEOUT", 600))        # KAE-side long-poll
    idle_timeout: int = field(default_factory=lambda: _env_int("KAE_MANAGER_IDLE_TIMEOUT", 900))          # runner-side (advisory)
    min_restart_interval: int = field(default_factory=lambda: _env_int("KAE_MANAGER_MIN_RESTART_INTERVAL", 60))
    cooldown: int = field(default_factory=lambda: _env_int("KAE_MANAGER_COOLDOWN", 120))

    # Queue / back-pressure
    max_queue: int = field(default_factory=lambda: _env_int("KAE_MANAGER_MAX_QUEUE", 8))

    # Priority scheduling (RFC 0022 §5.6). `concurrency` is how many requests
    # may be in flight to the Runner at once; the reserved slot that keeps
    # bulk from occupying everything only exists when it is 2 or more.
    concurrency: int = field(default_factory=lambda: _env_int("KAE_MANAGER_CONCURRENCY", 2))
    # How long a request waits before it is promoted one class. Bounds
    # starvation of bulk work without letting it reach `interactive`.
    aging_seconds: int = field(default_factory=lambda: _env_int("KAE_MANAGER_AGING_SECONDS", 300))
    # Share of the weekly GPU quota that bulk tasks may burn (RFC 0022 §7.2).
    # Exhausting it stops translation, never OCR.
    bulk_budget_minutes: int = field(default_factory=lambda: _env_int("KAE_MANAGER_BULK_BUDGET_MINUTES", 1080))

    # Announce endpoint hardening (RFC 0022 §5.2)
    # `announce_allow_local`: accept loopback/private URLs (dev/tests only).
    announce_allow_local: bool = field(default_factory=lambda: os.environ.get(
        "KAE_MANAGER_ANNOUNCE_ALLOW_LOCAL", "0") == "1")
    # Minimum seconds between accepted announce calls (rate limit against spam).
    announce_min_interval: int = field(default_factory=lambda: _env_int("KAE_MANAGER_ANNOUNCE_MIN_INTERVAL", 2))

    # Roles this managed agent declares to KAE (surfaced in /health).
    roles: List[str] = field(default_factory=lambda: _env_list(
        "KAE_MANAGER_ROLES", ["table", "formula", "vision"],
    ))

    # Kaggle-backend specifics (used only when backend="kaggle").
    kaggle_kernel: str = field(default_factory=lambda: os.environ.get("KAE_KAGGLE_KERNEL", ""))           # "<user>/<slug>"
    kaggle_kernel_dir: str = field(default_factory=lambda: os.environ.get("KAE_KAGGLE_KERNEL_DIR", ""))   # local folder

    def __post_init__(self) -> None:
        if self.concurrency < 1:
            raise ValueError("KAE_MANAGER_CONCURRENCY must be >= 1")
        if self.max_queue < 0:
            raise ValueError("KAE_MANAGER_MAX_QUEUE must be >= 0")
        if self.announce_min_interval < 0:
            raise ValueError("KAE_MANAGER_ANNOUNCE_MIN_INTERVAL must be >= 0")
        if self.bulk_budget_minutes < 0:
            raise ValueError("KAE_MANAGER_BULK_BUDGET_MINUTES must be >= 0")
