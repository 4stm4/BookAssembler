"""Out-of-process plugin sandbox (RFC 0010 §4.2).

Third-party plugin code never runs inside the KAE process. It executes in a spawned
child with a memory cap and — unless the manifest grants it — no network, and talks
back only through a Mutation Delta (RFC 0010 §5). A plugin that crashes, hangs, or
exhausts its memory budget takes down only its own process (§6.2).
"""

import importlib
import json
import logging
import multiprocessing
import os
import queue
import signal
import sys
import threading
import traceback
import types
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, Optional

from src.errors import ErrorCategory, KAEError
from src.plugins.manifest import PluginPermissions

log = logging.getLogger(__name__)

_KILL_GRACE_SECONDS = 1.0
MAX_PLUGIN_STATE_BYTES = 16 * 1024 * 1024
MAX_PLUGIN_RESULT_BYTES = 4 * 1024 * 1024


class PluginExecutionError(KAEError):
    """Raised when sandboxed plugin execution fails, times out, or is killed."""

    category = ErrorCategory.PLUGIN_EXECUTION_FAILURE


class PluginSandboxRunner(ABC):
    """Interface for plugin execution isolation (RFC 0010 §4.2)."""

    @abstractmethod
    def run_analyzer_sandboxed(
        self,
        plugin_id: str,
        analyzer_class: str,
        doc_state: Dict[str, Any],
        timeout_sec: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Run a plugin analyzer in isolation and return its Mutation Delta."""


class SubprocessSandboxRunner(PluginSandboxRunner):
    """Sandbox backed by a spawned child process with rlimit and network guards."""

    def __init__(
        self,
        permissions: PluginPermissions,
        import_root: Optional[Path] = None,
    ) -> None:
        self._permissions = permissions
        self._import_root = import_root.resolve() if import_root else None

    def run_analyzer_sandboxed(
        self,
        plugin_id: str,
        analyzer_class: str,
        doc_state: Dict[str, Any],
        timeout_sec: Optional[int] = None,
    ) -> Dict[str, Any]:
        timeout = timeout_sec or self._permissions.timeout_seconds
        # Spawn transports only a bounded JSON byte string, rather than a
        # second arbitrarily large graph of Python objects before rlimit runs.
        state_bytes = _encode_message(doc_state, MAX_PLUGIN_STATE_BYTES)
        ctx = multiprocessing.get_context("spawn")
        receiver, sender = ctx.Pipe(duplex=False)
        process = ctx.Process(
            target=_sandbox_main,
            args=(
                sender,
                analyzer_class,
                state_bytes,
                self._permissions.max_memory_mb,
                self._permissions.allow_network,
                str(self._import_root) if self._import_root else None,
            ),
            daemon=True,
        )

        process.start()
        sender.close()
        messages: queue.Queue[Any] = queue.Queue(maxsize=1)

        def receive() -> None:
            try:
                messages.put(receiver.recv_bytes(MAX_PLUGIN_RESULT_BYTES))
            except (EOFError, OSError) as exc:
                messages.put(exc)

        # Reading a partial/malformed frame must not escape the timeout. A
        # plugin may die halfway through a write or send a header then hang.
        reader = threading.Thread(target=receive, daemon=True)
        reader.start()
        try:
            try:
                raw = messages.get(timeout=timeout)
            except queue.Empty:
                raise PluginExecutionError(
                    f"Plugin {plugin_id} exceeded its timeout of {timeout}s"
                ) from None
            if isinstance(raw, EOFError):
                payload = None
            elif isinstance(raw, OSError):
                raise PluginExecutionError(
                    f"Plugin {plugin_id} returned an oversized or invalid IPC result"
                ) from raw
            else:
                try:
                    payload = json.loads(raw)
                except (ValueError, UnicodeDecodeError) as exc:
                    raise PluginExecutionError(
                        f"Plugin {plugin_id} returned invalid JSON"
                    ) from exc
        finally:
            _terminate(process)
            receiver.close()
            reader.join(_KILL_GRACE_SECONDS)

        if payload is None:
            raise PluginExecutionError(
                f"Plugin {plugin_id} died without returning a result "
                f"(exit code {process.exitcode})"
            )
        if not isinstance(payload, dict):
            raise PluginExecutionError(f"Plugin {plugin_id} returned an invalid IPC message")
        if not payload.get("ok"):
            child_tb = payload.get("traceback")
            if isinstance(child_tb, str) and child_tb.strip():
                log.warning(
                    "Plugin %s sandbox traceback:\n%s",
                    plugin_id,
                    child_tb[:4096],
                )
            raise PluginExecutionError(
                f"Plugin {plugin_id} failed: {payload.get('error')}"
            )

        delta = payload.get("delta")
        if not isinstance(delta, dict):
            raise PluginExecutionError(
                f"Plugin {plugin_id} did not return a Mutation Delta object"
            )
        # The authenticated package identity wins over anything returned by
        # untrusted code; a plugin cannot forge another plugin's provenance.
        delta["plugin_id"] = plugin_id
        return delta


def _terminate(process: Any) -> None:
    if process.is_alive():
        pid = getattr(process, "pid", None)
        if pid is not None and hasattr(os, "killpg"):
            try:
                os.killpg(pid, signal.SIGKILL)
            except OSError:
                process.kill()
        else:
            process.kill()
    process.join(_KILL_GRACE_SECONDS)


def _sandbox_main(
    sender: Any,
    analyzer_class: str,
    state_bytes: bytes,
    max_memory_mb: int,
    allow_network: bool,
    import_root: Optional[str],
) -> None:
    """Child-process entry point. Must stay importable at module level for spawn."""
    try:
        # Place the sandbox child in its own session/process group so _terminate
        # can reap any subprocesses spawned by untrusted code on timeout.
        if hasattr(os, "setsid"):
            try:
                os.setsid()
            except OSError:
                pass
        _apply_memory_limit(max_memory_mb)
        doc_state = json.loads(state_bytes)
        if not allow_network:
            _block_network()
        # Generated bytecode is neither part of signed source packages nor
        # needed for one-shot children. Do not create caches in snapshots.
        sys.dont_write_bytecode = True
        if import_root:
            sys.path.insert(0, import_root)

        module_path, _, class_name = analyzer_class.rpartition(".")
        if not module_path:
            raise ValueError(f"Entry point is not a dotted path: {analyzer_class!r}")
        if import_root:
            # Resolve package modules under a private namespace. A plugin may
            # legitimately use ``src.foo`` even though the core's ``src`` is
            # already imported in this spawned interpreter. Note: plugins using
            # a ``src/`` layout should use relative imports (``from .helper``)
            # rather than absolute ``from src.helper`` (which resolves to core).
            namespace = "_kae_verified_plugin"
            package_module = types.ModuleType(namespace)
            package_module.__path__ = [import_root]
            package_module.__package__ = namespace
            sys.modules[namespace] = package_module
            module = importlib.import_module(f"{namespace}.{module_path}")
        else:
            module = importlib.import_module(module_path)
        if import_root:
            module_file = getattr(module, "__file__", None)
            if not module_file or not Path(module_file).resolve().is_relative_to(
                Path(import_root).resolve()
            ):
                raise ValueError("Plugin entry point is outside its verified package")
        plugin_cls = getattr(module, class_name)

        sender.send_bytes(_encode_message(
            {"ok": True, "delta": plugin_cls().run_sandboxed(doc_state)},
            MAX_PLUGIN_RESULT_BYTES,
        ))
    except BaseException as exc:  # MemoryError and SystemExit must reach the parent too
        try:
            sender.send_bytes(_encode_message(
                {
                    "ok": False,
                    "error": f"{type(exc).__name__}: {exc}",
                    "traceback": traceback.format_exc(),
                },
                MAX_PLUGIN_RESULT_BYTES,
            ))
        except Exception as exc:
            log.debug("Plugin sandbox could not send its failure report (%s)", type(exc).__name__)
    finally:
        sender.close()


def _encode_message(value: Any, limit: int) -> bytes:
    """Serialize bounded JSON without ever unpickling child-controlled data."""
    result = bytearray()
    try:
        for chunk in json.JSONEncoder(ensure_ascii=False, allow_nan=False).iterencode(value):
            encoded = chunk.encode("utf-8")
            if len(result) + len(encoded) > limit:
                raise PluginExecutionError("Plugin IPC message exceeds its size limit")
            result.extend(encoded)
    except (TypeError, ValueError) as exc:
        raise PluginExecutionError(f"Plugin IPC message is not JSON data: {exc}") from exc
    return bytes(result)


def _apply_memory_limit(max_memory_mb: int) -> None:
    if max_memory_mb <= 0:
        return
    try:
        import resource
    except ImportError:  # non-POSIX: the timeout and process boundary still apply
        log.warning("resource module unavailable; plugin memory cap not enforced")
        return
    limit = max_memory_mb * 1024 * 1024
    resource.setrlimit(resource.RLIMIT_AS, (limit, limit))


def _block_network() -> None:
    import socket

    def _denied(*_args: Any, **_kwargs: Any) -> Any:
        raise PermissionError("Plugin manifest does not grant network access")

    class _DeniedSocket:
        def __new__(cls, *_args: Any, **_kwargs: Any) -> Any:
            raise PermissionError("Plugin manifest does not grant network access")

    socket.socket = _DeniedSocket  # type: ignore[misc,assignment]
    socket.SocketType = _DeniedSocket  # type: ignore[misc,assignment]
    socket.create_connection = _denied  # type: ignore[assignment]
    for name in (
        "fromfd", "socketpair", "getaddrinfo", "gethostbyaddr",
        "gethostbyname", "gethostbyname_ex", "getnameinfo", "create_server",
    ):
        if hasattr(socket, name):
            setattr(socket, name, _denied)
    _low = sys.modules.get("_socket")
    if _low is not None:
        for name in (
            "socket", "SocketType", "socketpair", "fromfd",
            "getaddrinfo", "gethostbyaddr", "gethostbyname",
            "gethostbyname_ex", "getnameinfo",
        ):
            if hasattr(_low, name):
                setattr(_low, name, _DeniedSocket if name == "SocketType" else _denied)
