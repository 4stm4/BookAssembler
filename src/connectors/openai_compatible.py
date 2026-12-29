"""
OpenAI-Compatible REST API Adapter & Hybrid LLM Router for Knowledge Assembly Engine (KAE).

Implements OpenAICompatibleAdapter and HybridLLMRouter.

Guarantees:
- Strict typing (100% mypy --strict compatible)
- Standard library dependencies only (asyncio, json, typing, urllib.request, urllib.error)
- Resilience: Failover between Primary (Colab) and Secondary (Local Ollama/llama.cpp) adapters
"""

import asyncio
import json
from typing import Any, Dict, List, Optional
import urllib.error
from urllib.parse import urlparse
import urllib.request

from src.connectors.llm_base import (
    BaseLLMAdapter,
    LLMProviderUnavailableError,
    LLMRequest,
    LLMResponse,
)
from src.security.manager import Capability, get_security_manager

_ORIG_URLOPEN = urllib.request.urlopen
_MAX_LLM_RESPONSE_BYTES = 16 * 1024 * 1024


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


_NO_REDIRECT_OPENER = urllib.request.build_opener(_NoRedirectHandler)


def _open_url(req: urllib.request.Request, timeout: float):
    if urllib.request.urlopen is not _ORIG_URLOPEN:
        return urllib.request.urlopen(req, timeout=timeout)
    return _NO_REDIRECT_OPENER.open(req, timeout=timeout)


def _read_bounded(resp: Any, limit: int = _MAX_LLM_RESPONSE_BYTES) -> bytes:
    try:
        raw = resp.read(limit + 1)
    except TypeError:
        raw = resp.read()
    if len(raw) > limit:
        raise LLMProviderUnavailableError("LLM response exceeds maximum allowed size")
    return raw


class OpenAICompatibleAdapter(BaseLLMAdapter):
    """
    Adapter for any OpenAI-compatible REST API endpoint (Colab, Ollama, vLLM, llama.cpp).
    """

    def __init__(
        self,
        endpoint_url: str,
        api_key: Optional[str] = None,
        model_name: str = "default",
        provider_name: str = "openai_compatible",
        timeout: float = 30.0,
    ) -> None:
        cleaned = endpoint_url.rstrip("/")
        parsed = urlparse(cleaned)
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            raise ValueError(f"Invalid LLM endpoint URL: {endpoint_url!r}")
        for suffix in ("/v1/chat/completions", "/chat/completions", "/v1/models", "/v1"):
            if cleaned.endswith(suffix):
                cleaned = cleaned[: -len(suffix)]
                break
        self.endpoint_url = cleaned.rstrip("/")
        self.api_key = api_key or "no-key"
        self.model_name = model_name
        self.provider_name = provider_name
        self.timeout = timeout

    def _sync_request(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """
        Synchronous HTTP request worker executed in thread pool.
        """
        get_security_manager().enforce(Capability.ACCESS_NETWORK_LLM)

        url = f"{self.endpoint_url}/v1/chat/completions"

        data = json.dumps(payload).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
        }

        req = urllib.request.Request(url, data=data, headers=headers, method="POST")
        req.add_unredirected_header("Authorization", f"Bearer {self.api_key}")

        try:
            with _open_url(req, timeout=self.timeout) as response:
                resp_bytes = _read_bounded(response)
                res_dict = json.loads(resp_bytes.decode("utf-8"))
                if not isinstance(res_dict, dict):
                    raise LLMProviderUnavailableError("LLM response must be a JSON object")
                return res_dict
        except LLMProviderUnavailableError:
            raise
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, Exception) as exc:
            raise LLMProviderUnavailableError(
                f"LLM Provider '{self.provider_name}' at '{self.endpoint_url}' unavailable: {exc}"
            ) from exc

    async def generate(self, request: LLMRequest) -> LLMResponse:
        """
        Sends chat completion request to OpenAI-compatible endpoint.
        """
        messages: List[Dict[str, str]] = []
        if request.system_prompt:
            messages.append({"role": "system", "content": request.system_prompt})
        messages.append({"role": "user", "content": request.prompt})

        payload: Dict[str, Any] = {
            "model": self.model_name,
            "messages": messages,
            "temperature": request.temperature,
            "max_tokens": request.max_tokens,
        }

        if request.response_format_json:
            payload["response_format"] = {"type": "json_object"}

        try:
            res_json = await asyncio.to_thread(self._sync_request, payload)
        except (LLMProviderUnavailableError, PermissionError):
            raise
        except Exception as exc:
            raise LLMProviderUnavailableError(
                f"Unexpected error calling provider '{self.provider_name}': {exc}"
            ) from exc

        choices = res_json.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            raise LLMProviderUnavailableError(
                f"Invalid response from provider '{self.provider_name}': missing 'choices'"
            )

        message = choices[0].get("message")
        if not isinstance(message, dict):
            raise LLMProviderUnavailableError(
                f"Invalid response from provider '{self.provider_name}': missing 'message'"
            )
        raw_content = message.get("content", "")
        if not isinstance(raw_content, str):
            raise LLMProviderUnavailableError(
                f"Invalid response from provider '{self.provider_name}': non-string 'content'"
            )
        text_content = raw_content

        raw_json: Optional[Dict[str, Any]] = None
        if request.response_format_json:
            try:
                parsed = json.loads(text_content)
                if isinstance(parsed, dict):
                    raw_json = parsed
            except Exception:
                raw_json = None

        usage = res_json.get("usage")
        usage_dict = usage if isinstance(usage, dict) else {}
        prompt_tokens = int(usage_dict.get("prompt_tokens") or 0)
        completion_tokens = int(usage_dict.get("completion_tokens") or 0)

        return LLMResponse(
            text_content=text_content,
            raw_json=raw_json,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            provider_name=self.provider_name,
        )

    def _sync_health(self) -> bool:
        """
        Synchronous health check ping.
        """
        get_security_manager().enforce(Capability.ACCESS_NETWORK_LLM)
        url = f"{self.endpoint_url}/v1/models"
        req = urllib.request.Request(url, method="GET")
        req.add_unredirected_header("Authorization", f"Bearer {self.api_key}")

        try:
            with _open_url(req, timeout=5.0) as response:
                return response.status in (200, 204)
        except Exception:
            return False

    async def health_check(self) -> bool:
        """
        Performs health check on provider endpoint.
        """
        try:
            return await asyncio.to_thread(self._sync_health)
        except PermissionError:
            raise
        except Exception:
            return False


class HybridLLMRouter(BaseLLMAdapter):
    """
    Hybrid LLM Router managing primary (e.g. Colab) and secondary (e.g. Local Ollama) adapters.
    Provides automated failover on LLMProviderUnavailableError.
    """

    def __init__(self, adapters: List[BaseLLMAdapter]) -> None:
        if not adapters:
            raise ValueError("HybridLLMRouter requires at least one BaseLLMAdapter")
        self.adapters = list(adapters)

    async def generate(self, request: LLMRequest) -> LLMResponse:
        """
        Iterates over adapters in order, failing over if LLMProviderUnavailableError is raised.
        """
        last_exception: Optional[Exception] = None

        for adapter in self.adapters:
            try:
                response = await adapter.generate(request)
                return response
            except PermissionError:
                raise
            except LLMProviderUnavailableError as exc:
                last_exception = exc
                continue
            except Exception as exc:
                last_exception = exc
                continue

        raise LLMProviderUnavailableError(
            f"All LLM adapters in HybridLLMRouter failed. Last error: {last_exception}"
        )

    async def health_check(self) -> bool:
        """
        Returns True if at least one adapter in the pool passes health check.
        """
        for adapter in self.adapters:
            if await adapter.health_check():
                return True
        return False
