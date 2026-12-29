"""
Agent router — shared helpers for role-based agent routing.

Reads the agent-manager config (persisted by the API) and picks a reachable
agent for a given role. Used by both the REST layer and pipeline analyzers so
routing rules stay in one place.
"""

import base64
import json
import logging
import os
import re
import socket
import threading
import time
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

from src.agents.tasks import clamp_priority, validate_payload

log = logging.getLogger(__name__)

# Must match src/api/app.py — same file the agent-manager REST layer writes.
AGENTS_CONFIG_PATH = os.path.join(
    os.environ.get("KAE_SSD_PATH", "/data/kae"), "agents.json"
)
# Fallback if env is different at write vs read time (legacy /data/kae).
_LEGACY_PATH = "/data/kae/agents.json"


def load_agents() -> List[dict]:
    for p in (AGENTS_CONFIG_PATH, _LEGACY_PATH):
        if os.path.exists(p):
            with open(p) as f:
                return json.load(f)
    return []


_MAX_AGENT_RESPONSE_BYTES = 16 * 1024 * 1024


def _read_bounded_json(resp: Any, limit: int = _MAX_AGENT_RESPONSE_BYTES) -> Any:
    try:
        raw = resp.read(limit + 1)
    except TypeError:
        raw = resp.read()
    if len(raw) > limit:
        raise ValueError("Agent response exceeds size limit")
    return json.loads(raw)


def _probe_ollama(host: str) -> Tuple[bool, List[str]]:
    try:
        req = urllib.request.Request(f"{host.rstrip('/')}/api/tags")
        with _open_no_redirect(req, timeout=3) as r:
            data = _read_bounded_json(r)
            return True, [m["name"] for m in data.get("models", [])]
    except Exception:
        return False, []


def agent_credential_bindings() -> Dict[str, Dict[str, str]]:
    """Load the operator's OpenAI credential IDs, endpoints and environment names."""
    try:
        bindings = json.loads(os.environ.get("KAE_AGENT_CREDENTIALS", "{}"))
    except ValueError:
        log.error("KAE_AGENT_CREDENTIALS must contain a JSON object")
        return {}
    if not isinstance(bindings, dict):
        return {}
    return {
        name: {"host": entry["host"].rstrip("/"), "api_key_env": entry["api_key_env"]}
        for name, entry in bindings.items()
        if isinstance(entry, dict)
        and isinstance(entry.get("host"), str)
        and entry["host"]
        and isinstance(entry.get("api_key_env"), str)
        and entry["api_key_env"]
    }


def agent_credential_id(agent: dict, bindings: Dict[str, Dict[str, str]]) -> str:
    if agent.get("kind") != "openai":
        return ""
    host = agent.get("host", "").rstrip("/")
    credential_id = agent.get("credential_id")
    if credential_id is not None:
        return credential_id if bindings.get(credential_id, {}).get("host") == host else ""
    # Older configs can keep their environment name when an operator has bound
    # that same name to the same endpoint through the server configuration.
    legacy = agent.get("api_key_env")
    return next(
        (
            name for name, binding in bindings.items()
            if binding["host"] == host and binding["api_key_env"] == legacy
        ),
        "",
    )


def _token_for_agent(agent: dict) -> Optional[str]:
    """Resolve a configured token or an operator-approved endpoint binding."""
    token = agent.get("token")
    if token:
        return str(token)
    bindings = agent_credential_bindings()
    credential_id = agent_credential_id(agent, bindings)
    if credential_id:
        return os.environ.get(bindings[credential_id]["api_key_env"]) or None
    return None


def _probe_openai(host: str, token: Optional[str] = None) -> Tuple[bool, List[str]]:
    """Probe an OpenAI-compatible endpoint via GET /v1/models."""
    try:
        req = urllib.request.Request(
            f"{host.rstrip('/')}/v1/models", headers={"Accept": "application/json"}
        )
        if token:
            req.add_unredirected_header("Authorization", f"Bearer {token}")
        with _open_no_redirect(req, timeout=5) as r:
            data = _read_bounded_json(r)
        values = data.get("data", data.get("models", []))
        models = []
        for item in values:
            name = item.get("id") or item.get("name") if isinstance(item, dict) else str(item)
            if name:
                models.append(name)
        return True, models
    except Exception as exc:
        log.warning("openai agent %s not reachable: %s", host, exc)
        return False, []


# A GPU agent sits behind a tunnel. One slow answer to one probe used to
# count as "no agent", and the analyzer that asked skipped its whole step in
# silence: OCR left 5 pages of "Programming the Z80" without text right after
# a restart, with the runner answering /health in 0.4 s a minute later. A
# second, longer look is cheap next to that; a dead tunnel fails at once on
# DNS and costs nothing.
_HEALTH_TIMEOUTS = (5, 15)


def _health(host: str) -> Optional[dict]:
    """The agent's /health body, or None once every look has failed."""
    last: Optional[Exception] = None
    for timeout in _HEALTH_TIMEOUTS:
        try:
            req = urllib.request.Request(f"{host}/health")
            with _open_no_redirect(req, timeout=timeout) as r:
                return _read_bounded_json(r)
        except Exception as exc:  # noqa: BLE001 — any failure is "not reachable"
            last = exc
            if not _is_timeout(exc):
                break
    log.warning("agent %s not reachable: %s", host, last)
    return None


def _probe_health(host: str) -> Tuple[bool, List[str]]:
    data = _health(host)
    if data is None:
        return False, []
    return True, data.get("tasks") or [data.get("model", "")]


def probe_managed(host: str) -> Tuple[bool, dict]:
    """/health of a Manager (RFC 0022 §4.1). Returns (reachable, health_body).

    Health body carries tasks, runner state, runner_url, queue_depth so the KAE
    agent-manager UI can render a live indicator (Stage 6).
    """
    data = _health(host)
    return (data is not None), (data or {})


_VISION_ROLES = {"table", "formula", "vision", "ocr"}

_OLLAMA_TEXT_NUM_PREDICT = int(os.environ.get("LLM_AGENT_NUM_PREDICT", "1024"))

_COOLDOWN_LOCK = threading.Lock()
_COOLDOWNS: Dict[Tuple[str, str], float] = {}


def mark_cooldown(host: str, model: Optional[str], seconds: float) -> None:
    """Record a rate-limit cooldown window for (host, model)."""
    if not host or seconds <= 0:
        return
    key = (host.rstrip("/"), str(model or ""))
    until = time.monotonic() + float(seconds)
    with _COOLDOWN_LOCK:
        prev = _COOLDOWNS.get(key, 0.0)
        if until > prev:
            _COOLDOWNS[key] = until


def cooldown_remaining(host: str, model: Optional[str]) -> float:
    """Seconds remaining in cooldown for (host, model), or 0.0."""
    if not host:
        return 0.0
    key = (host.rstrip("/"), str(model or ""))
    now = time.monotonic()
    with _COOLDOWN_LOCK:
        until = _COOLDOWNS.get(key, 0.0)
        if until <= now:
            _COOLDOWNS.pop(key, None)
            return 0.0
        return until - now


def _probe_agent_entry(
    a: dict, probe_cache: Optional[Dict[Tuple[str, str], Tuple[bool, List[str]]]] = None
) -> Tuple[Optional[str], Optional[str], str]:
    """Probe a single configured agent dict and return (host, model, kind) or (None, None, '')."""
    kind = a.get("kind", "ollama")
    host = a["host"]
    if kind == "managed":
        ok, health = probe_managed(host)
        if ok and health.get("runner") == "up":
            tasks = health.get("tasks") or []
            return host, (a.get("active_model") or (tasks[0] if tasks else None)), kind
        return None, None, ""
    cache_key = (kind, host.rstrip("/"))
    if probe_cache is not None and cache_key in probe_cache:
        ok, models = probe_cache[cache_key]
    else:
        if kind == "openai":
            ok, models = _probe_openai(host, _token_for_agent(a))
        elif kind in ("got-ocr", "multimodel"):
            ok, models = _probe_health(host)
        else:
            ok, models = _probe_ollama(host)
        if probe_cache is not None:
            probe_cache[cache_key] = (ok, models)
    if ok:
        return host, (a.get("active_model") or (models[0] if models else None)), kind
    return None, None, ""


def pick_all(role: str) -> List[Tuple[str, Optional[str], str]]:
    """Return all reachable (host, model, kind) agents declaring `role`.

    For non-vision text roles, falls back to all reachable ollama agents if none
    explicitly declare `role`. Deduplicates identical endpoints/models in order.
    """
    probe_cache: Dict[Tuple[str, str], Tuple[bool, List[str]]] = {}
    found: List[Tuple[str, Optional[str], str]] = []
    seen: set[Tuple[str, Optional[str], str]] = set()
    agents = load_agents()
    for a in agents:
        if role not in (a.get("roles") or []):
            continue
        res = _probe_agent_entry(a, probe_cache)
        if res[0] and res not in seen:
            seen.add(res)
            found.append(res)
    if found or role in _VISION_ROLES:
        return found
    for a in agents:
        if a.get("kind", "ollama") == "ollama":
            res = _probe_agent_entry({**a, "kind": "ollama"}, probe_cache)
            if res[0] and res not in seen:
                seen.add(res)
                found.append(res)
    return found


def pick(role: str) -> Tuple[Optional[str], Optional[str], str]:
    """Return (host, model, kind) of the first reachable agent with `role`.

    Vision roles (table/formula/vision) require an agent that actually declares
    them — an ollama fallback can't do OCR/vision. Text roles fall back to any
    reachable ollama so existing translate/refine paths keep working.
    """
    for a in load_agents():
        if role not in (a.get("roles") or []):
            continue
        kind = a.get("kind", "ollama")
        if kind == "managed":
            ok, health = probe_managed(a["host"])
            # Manager is reachable ≠ Runner is ready. Only route inference here
            # when the Runner is UP; otherwise the request would sit in queue.
            if ok and health.get("runner") == "up":
                tasks = health.get("tasks") or []
                return a["host"], (a.get("active_model")
                                   or (tasks[0] if tasks else None)), kind
            continue
        if kind == "openai":
            ok, models = _probe_openai(a["host"], _token_for_agent(a))
            if ok:
                return a["host"], (a.get("active_model") or (models[0] if models else None)), kind
            continue
        ok, models = (_probe_health if kind in ("got-ocr", "multimodel") else _probe_ollama)(a["host"])
        if ok:
            return a["host"], (a.get("active_model") or (models[0] if models else None)), kind
    if role in _VISION_ROLES:
        return None, None, ""
    for a in load_agents():
        if a.get("kind", "ollama") == "ollama":
            ok, models = _probe_ollama(a["host"])
            if ok:
                return a["host"], (a.get("active_model") or (models[0] if models else None)), "ollama"
    return None, None, "ollama"


def _token_for_host(host: Optional[str]) -> Optional[str]:
    """Look up the configured Bearer token for this endpoint."""
    if not host:
        return None
    target = host.rstrip("/")
    for a in load_agents():
        if a.get("host", "").rstrip("/") == target:
            token = _token_for_agent(a)
            if token:
                return token
    return None


def _image_mime(image_bytes: bytes) -> str:
    if image_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if image_bytes.startswith(b"RIFF") and image_bytes[8:12] == b"WEBP":
        return "image/webp"
    return "image/jpeg"


def _extract_openai_text(data: dict) -> str:
    choices = data.get("choices") or []
    choice = choices[0] if choices and isinstance(choices[0], dict) else {}
    message = choice.get("message") if isinstance(choice.get("message"), dict) else {}
    raw = message.get("content")
    if isinstance(raw, list):
        text = "".join(
            str(part.get("text") or part.get("content") or "")
            if isinstance(part, dict) else str(part)
            for part in raw
        )
    elif isinstance(raw, str):
        text = raw
    else:
        text = ""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.I)
    return text.strip()


def _call_openai(
    host: str,
    task: str,
    image_bytes: Optional[bytes],
    b64: Optional[str],
    prompt: Optional[str],
    model: Optional[str],
    timeout: Optional[int],
    attempts: Optional[int],
    max_new_tokens: Optional[int],
) -> Optional[str]:
    if not host:
        log.error("no openai agent available for task %r", task)
        return None
    model_name = model or "auto"
    if b64 is not None and image_bytes is not None:
        mime = _image_mime(image_bytes)
        content: Any = [
            {"type": "text", "text": prompt or f"Describe this image for {task}."},
            {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}},
        ]
    else:
        content = prompt or ""
    payload: dict = {
        "model": model_name,
        "stream": False,
        "temperature": 0.0,
        "messages": [{"role": "user", "content": content}],
    }
    if max_new_tokens:
        payload["max_tokens"] = int(max_new_tokens)
    lower_model = model_name.lower()
    if any(tag in lower_model for tag in ("glm", "deepseek", "nemotron", "openrouter/free")):
        payload["reasoning_effort"] = "low"
    bodies = [payload]
    if "reasoning_effort" in payload:
        bodies.append({k: v for k, v in payload.items() if k != "reasoning_effort"})
    headers: dict = {"Content-Type": "application/json"}
    token = _token_for_host(host)
    url = f"{host.rstrip('/')}/v1/chat/completions"
    req_timeout = timeout or INFER_TIMEOUT
    req_attempts = attempts or INFER_ATTEMPTS
    for body in bodies:
        encoded = json.dumps(body).encode()
        fallback_400 = False
        for attempt in range(req_attempts):
            try:
                req = urllib.request.Request(url, data=encoded, headers=headers)
                if token:
                    req.add_unredirected_header("Authorization", f"Bearer {token}")
                with _open_no_redirect(req, timeout=req_timeout) as r:
                    return _extract_openai_text(_read_bounded_json(r))
            except urllib.error.HTTPError as exc:
                log.warning("openai %s (%s) attempt %d/%d: HTTP %s",
                            url, model_name, attempt + 1, req_attempts, exc.code)
                if exc.code == 400 and body is bodies[0] and len(bodies) > 1:
                    fallback_400 = True
                    break
                if exc.code in (429, 502, 503, 504):
                    if exc.code == 429:
                        retry_hdr = exc.headers.get("Retry-After") if exc.headers else None
                        try:
                            delay = max(2.0, min(20.0, float(retry_hdr))) if retry_hdr else min(15.0, INFER_BACKOFF * (attempt + 1) * 2.0)
                        except (TypeError, ValueError):
                            delay = min(15.0, INFER_BACKOFF * (attempt + 1) * 2.0)
                        mark_cooldown(host, model_name, delay)
                    else:
                        delay = min(10.0, INFER_BACKOFF * (attempt + 1))
                    if attempt + 1 < req_attempts:
                        time.sleep(min(delay, 10.0))
                        continue
                break
            except Exception as exc:
                log.warning("openai %s (%s) attempt %d/%d: %s",
                            url, model_name, attempt + 1, req_attempts, exc)
                if not _is_timeout(exc):
                    break
                if attempt + 1 < req_attempts:
                    time.sleep(INFER_BACKOFF * (attempt + 1))
        if not fallback_400:
            break
    return None


# A classification answers in ~1.7s; the ceiling is for a page that turns out
# heavier than expected. OCR needs its own, far larger budget — see OCR_TIMEOUT.
# The Runner serializes inference (one generation at a time, pool.py) and
# may generate up to 2048 tokens — ~100 s on a T4. At 45 s a long answer
# timed out, the retry queued behind the generation the Runner was still
# running for nobody, and the next requests timed out behind both: PageAgent
# on "Programming the Z80" got 1 answer per minute and 6 timeouts per 5.
# The wait has to cover the queue (PageAgent keeps 2 in flight) and the
# longest answer.
INFER_TIMEOUT = int(os.environ.get("KAE_INFER_TIMEOUT", "240"))
INFER_ATTEMPTS = 3
INFER_BACKOFF = 2.0     # seconds, linear


def _is_timeout(exc: Exception) -> bool:
    return isinstance(exc, socket.timeout) or "timed out" in str(exc)


_ORIG_URLOPEN = urllib.request.urlopen


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


_NO_REDIRECT_OPENER = urllib.request.build_opener(_NoRedirect)


def _open_no_redirect(req: urllib.request.Request, timeout: int):
    if urllib.request.urlopen is not _ORIG_URLOPEN:
        return urllib.request.urlopen(req, timeout=timeout)
    return _NO_REDIRECT_OPENER.open(req, timeout=timeout)


def _post_infer(
    url: str, payload: bytes, headers: dict,
    timeout: Optional[int] = None, attempts: Optional[int] = None,
) -> Tuple[Optional[str], Optional[Exception]]:
    """POST to one inference endpoint, retrying only on read timeout.

    Returns (text, None) on success or (None, last_exception) on failure, so the
    caller can tell a saturated link apart from a wrong endpoint.
    """
    last: Optional[Exception] = None
    timeout = timeout or INFER_TIMEOUT
    attempts = attempts or INFER_ATTEMPTS
    for attempt in range(attempts):
        try:
            req_headers = {k: v for k, v in headers.items() if k.lower() != "authorization"}
            req = urllib.request.Request(url, data=payload, headers=req_headers)
            for k, v in headers.items():
                if k.lower() == "authorization":
                    req.add_unredirected_header("Authorization", v)
            with _open_no_redirect(req, timeout=timeout) as r:
                return _read_bounded_json(r).get("text", ""), None
        except Exception as exc:
            last = exc
            log.warning("agent %s attempt %d/%d: %s",
                        url, attempt + 1, attempts, exc)
            if not _is_timeout(exc):
                break
            if attempt + 1 < attempts:
                time.sleep(INFER_BACKOFF * (attempt + 1))
    return None, last


def _ollama_generate(host: str, body: dict, timeout: int) -> dict:
    request = urllib.request.Request(
        f"{host.rstrip('/')}/api/generate", data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with _open_no_redirect(request, timeout=timeout) as response:
        return _read_bounded_json(response)


def configured_ollama_models() -> list[str]:
    """Model names offered by configured Ollama connections, without endpoint credentials."""
    return list(dict.fromkeys(
        agent["active_model"] for agent in load_agents()
        if agent.get("kind") == "ollama" and agent.get("host") and agent.get("active_model")
    ))


def generate_configured_text(model: str, prompt: str, seed: int, temperature: float, max_tokens: int) -> dict:
    """Generate on the requested configured model, retaining provider usage counters."""
    for agent in load_agents():
        if agent.get("kind") != "ollama" or agent.get("active_model") != model or not agent.get("host"):
            continue
        host = agent["host"]
        available, models = _probe_ollama(host)
        if not available or model not in models:
            continue
        request = {"model": model, "prompt": prompt, "stream": False,
                   "options": {"temperature": temperature, "seed": seed, "num_predict": max_tokens}}
        if model.casefold().split(":", 1)[0] == "gemma4":
            request["think"] = False
        try:
            reply = _ollama_generate(host, request, 150)
        except (OSError, ValueError) as exc:
            raise RuntimeError(f"Ollama generation failed for {model}: {type(exc).__name__}") from exc
        if reply.get("model") and reply["model"] != model:
            raise RuntimeError(f"Ollama returned a different model from the requested {model}")
        usage = {key: reply[key] for key in ("prompt_eval_count", "eval_count", "total_duration")
                 if type(reply.get(key)) is int}
        return {"text": str(reply.get("response") or ""), "usage": usage or None,
                "truncated": reply.get("done_reason") == "length"}
    raise RuntimeError(f"Configured Ollama model is unavailable: {model}")



def call_infer(
    host: str, task: str, image_png: Optional[bytes] = None,
    prompt: Optional[str] = None, kind: str = "multimodel",
    model: Optional[str] = None,
    timeout: Optional[int] = None, attempts: Optional[int] = None,
    priority: Optional[int] = None,
    max_new_tokens: Optional[int] = None,
) -> Optional[str]:
    """Send a task to an agent for inference (RFC 0022 §4.2, §4.4).

    `max_new_tokens` caps the answer at the longest a right one can be, so a
    decode that starts repeating itself stops there instead of at the
    agent's ceiling.

    `image_png` is required only by image tasks; `refine` and `translate`
    carry a prompt instead. `priority` is a proposal — the server caps it per
    task (§9 inv.8), and it is clamped here too so an obviously wrong class
    never leaves the process.

    Supports multimodel, got-ocr and ollama.
    """
    problem = validate_payload(task, has_image=image_png is not None,
                               has_prompt=bool(prompt))
    if problem:
        # Fail before the round trip: the Runner would answer 400 anyway, and
        # a queued bad request still occupies a slot while it waits.
        log.warning("refusing to send %s: %s", task, problem)
        return None

    b64 = base64.b64encode(image_png).decode() if image_png is not None else None

    if kind == "openai":
        return _call_openai(
            host, task, image_png, b64, prompt, model,
            timeout=timeout, attempts=attempts, max_new_tokens=max_new_tokens,
        )

    if kind == "ollama":
        options: dict = {"temperature": 0.0, "seed": 42}
        if max_new_tokens:
            options["num_predict"] = int(max_new_tokens)
        elif b64 is None:
            # A text reply: a translated paragraph runs past ollama's default
            # cap and came back cut mid-sentence (see agents/text.py).
            options["num_predict"] = _OLLAMA_TEXT_NUM_PREDICT
        body = {
            "model": model or "llava:7b",
            "prompt": prompt or f"Describe this image for {task}.",
            "stream": False,
            "options": options,
        }
        if b64 is not None:
            body["images"] = [b64]
        if model and model.casefold().split(":", 1)[0] == "gemma4":
            # Thinking can use the full budget and leave an empty response.
            body["think"] = False
        try:
            # On an ARM CPU a long text reply takes minutes, not seconds.
            return _ollama_generate(host, body, timeout or 120).get("response", "")
        except Exception as exc:
            log.warning("ollama vision %s failed: %s", host, exc)
            return None

    if not host:
        # pick() returns (None, None, "") when no agent with this role is
        # reachable, and callers pass that straight through. Without this the
        # failure surfaced deep inside URL building as
        # "AttributeError: 'NoneType' object has no attribute 'rstrip'",
        # which says nothing about the actual cause - the Runner being down.
        log.error("no agent available for task %r", task)
        return None

    body: dict = {"task": task, "priority": int(clamp_priority(task, priority))}
    if b64 is not None:
        body["image_b64"] = b64
    if prompt:
        body["prompt"] = prompt
    if max_new_tokens:
        body["max_new_tokens"] = int(max_new_tokens)
    payload = json.dumps(body).encode()
    headers: dict = {"Content-Type": "application/json"}
    token = _token_for_host(host)
    if token:
        headers["Authorization"] = f"Bearer {token}"
    # A role gets its own route (RFC 0022 §4.4) so a request can never land
    # in the wrong queue by a wrong `task` string; /infer is kept as the
    # fallback for a Runner still on the shared-envelope version, and /ocr as
    # the legacy alias that only ever spoke image payloads (RFC 0022 §4.1).
    _ROLE_PATHS = {"vision": "/vision", "table": "/table", "formula": "/formula",
                   "refine": "/refine", "translate": "/translate"}
    role_path = _ROLE_PATHS.get(task)
    if role_path:
        paths = (role_path, "/infer") if b64 is None else (role_path, "/infer", "/ocr")
    else:
        paths = ("/infer",) if b64 is None else ("/infer", "/ocr")
    for path in paths:
        text, exc = _post_infer(f"{host}{path}", payload, headers,
                                timeout=timeout, attempts=attempts)
        if text is not None:
            return text
        # Fall back only when the route itself is absent (404/405); never bypass
        # 429 quota/queue rejection, 401/403 auth, or timeouts onto /ocr.
        if exc is not None and _is_timeout(exc):
            break
        if isinstance(exc, urllib.error.HTTPError) and exc.code not in (404, 405):
            break
    log.warning("agent inference failed at %s", host)
    return None


def call_infer_with_failover(
    agents: List[Tuple[str, Optional[str], str]],
    task: str,
    image_png: Optional[bytes] = None,
    prompt: Optional[str] = None,
    *,
    start_index: int = 0,
    timeout: Optional[int] = None,
    attempts: Optional[int] = None,
    priority: Optional[int] = None,
    max_new_tokens: Optional[int] = None,
) -> Optional[str]:
    """Try reachable agents in round-robin order starting from `start_index`."""
    if not agents:
        return None
    n = len(agents)
    offset = start_index % n
    ordered = agents[offset:] + agents[:offset]
    for idx, (host, model, kind) in enumerate(ordered):
        if not host:
            continue
        reply = call_infer(
            host,
            task,
            image_png,
            prompt=prompt,
            kind=kind,
            model=model,
            timeout=timeout,
            attempts=attempts,
            priority=priority,
            max_new_tokens=max_new_tokens,
        )
        if reply and reply.strip():
            return reply
        if idx + 1 < n:
            log.warning(
                "failover: %s (%s/%s) returned empty on task=%s; trying next agent",
                host, model, kind, task,
            )
    return None
