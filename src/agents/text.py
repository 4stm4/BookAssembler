"""Text generation, GPU first (RFC 0022 §4.4, §7.2).

`refine` and `translate` are the two heaviest stages of the pipeline and until
v1.2.0 neither could reach the GPU: `/infer` required an image, so both ran on
the rpi5 CPU while the card idled between pages. One measured run shows the
cost — "LLM time budget exhausted (357s), skipping 83 blocks".

Order here is GPU, then edge cluster. The fallback is not a nicety: bulk work
has its own slice of the weekly quota (§7.2), and when it runs out the Manager
answers 429 by design. Translation continuing slowly on ARM is the intended
outcome of that; failing outright is not.
"""

import http.client
import json
import logging
import os
import urllib.error
import urllib.request
from typing import Optional

from src.agents.router import call_infer, pick
from src.agents.tasks import Priority

log = logging.getLogger(__name__)


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, str(default)))
    except ValueError:
        return default


_ORIG_URLOPEN = urllib.request.urlopen
_MAX_EDGE_RESPONSE_BYTES = 8 * 1024 * 1024


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


_NO_REDIRECT_OPENER = urllib.request.build_opener(_NoRedirect)

#: Edge-cluster ollama, used when the GPU declines or is unreachable.
EDGE_URL = os.environ.get("LLM_AGENT_URL", "http://192.168.88.199:11434")
EDGE_MODEL = os.environ.get("LLM_AGENT_MODEL", "qwen2.5:7b")
EDGE_TIMEOUT = _env_int("LLM_AGENT_TIMEOUT", 120)
# A translated paragraph routinely runs past 256 tokens (Russian output is
# longer than the English source), and the reply was silently cut mid-sentence.
EDGE_NUM_PREDICT = _env_int("LLM_AGENT_NUM_PREDICT", 1024)


def _edge_generate(prompt: str, host: Optional[str] = None,
                   model: Optional[str] = None,
                   timeout: Optional[int] = None) -> Optional[str]:
    """Generate on the edge cluster's ollama."""
    model_name = model or EDGE_MODEL
    body = {
        "model": model_name,
        "prompt": prompt,
        "stream": False,
        # RFC 0012 §3.1: deterministic LLM calls.
        "options": {"temperature": 0.0, "seed": 42, "num_predict": EDGE_NUM_PREDICT},
        "keep_alive": "10m",
    }
    if model_name.casefold().split(":", 1)[0] == "gemma4":
        # Return usable text before reasoning can consume the output budget.
        body["think"] = False
    base = (host or EDGE_URL).rstrip("/")
    req = urllib.request.Request(
        f"{base}/api/generate", data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    try:
        opener = urllib.request.urlopen if urllib.request.urlopen is not _ORIG_URLOPEN else _NO_REDIRECT_OPENER.open
        with opener(req, timeout=timeout or EDGE_TIMEOUT) as resp:
            try:
                raw = resp.read(_MAX_EDGE_RESPONSE_BYTES + 1)
            except TypeError:
                raw = resp.read()
            if len(raw) > _MAX_EDGE_RESPONSE_BYTES:
                log.warning("edge LLM response exceeded size cap")
                return None
            data = json.loads(raw)
            if not isinstance(data, dict):
                return None
            val = data.get("response", "")
            return val if isinstance(val, str) else None
    except (
        urllib.error.URLError,
        TimeoutError,
        json.JSONDecodeError,
        http.client.HTTPException,
        ConnectionResetError,
        UnicodeDecodeError,
    ) as e:
        log.warning("edge LLM call failed: %s", e)
        return None


def generate_text(prompt: str, task: str = "refine",
                  host: Optional[str] = None,
                  model: Optional[str] = None,
                  timeout: Optional[int] = None) -> Optional[str]:
    """Answer `prompt`, preferring the GPU agent.

    `host` forces the edge cluster — the caller already knows where it wants to
    go, so no discovery happens and no GPU slot is taken.
    """
    if host is None:
        agent_host, agent_model, kind = pick(task)
        if agent_host:
            text = call_infer(agent_host, task, prompt=prompt, kind=kind,
                              model=model or agent_model,
                              timeout=timeout,
                              priority=int(Priority.BULK))
            if text:
                return text
            # None covers a refusal (429 over the bulk budget), a dead tunnel
            # and a timeout alike. All three mean the same thing to us: this
            # work has to happen somewhere else.
            log.info("GPU declined %s; falling back to the edge cluster", task)
    return _edge_generate(prompt, host=host, model=model, timeout=timeout)
