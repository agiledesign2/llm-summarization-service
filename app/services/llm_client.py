import os
import time
import asyncio
import random
from app.core.config import settings
from typing import Any, Dict, Optional

import openai
try:
    # OpenAI Python v2+ exposes OpenAI client class
    from openai import OpenAI
except Exception:
    OpenAI = None

# move commonly used error types into variables (works across v1/v2)
RateLimitError = getattr(openai, "RateLimitError", getattr(openai, "error", None))
APIError = getattr(openai, "APIError", getattr(openai, "error", None))
OpenAIError = getattr(openai, "OpenAIError", Exception)


class LLMClient:
    """
    OpenAI-backed async LLM client. Uses app.core.config.settings for config.
    Compatible with OpenAI python client v2.x when available, falls back to
    older openai module API if necessary.
    """

    def __init__(self):
        # prefer configured settings, fall back to legacy env vars
        self.api_key = settings.PROVIDER_API_KEY or os.getenv("OPENAI_API_KEY")
        if not self.api_key:
            raise RuntimeError("Missing PROVIDER_API_KEY / OPENAI_API_KEY")

        # prefer the new OpenAI client if available, otherwise set API key on module
        self._client: Optional[Any] = None
        if OpenAI is not None:
            # instantiate client (sync object that supports async methods)
            try:
                self._client = OpenAI(api_key=self.api_key)
            except TypeError:
                # some versions accept no api_key kwarg; fall back to setting global key
                openai.api_key = self.api_key
                self._client = None
        else:
            openai.api_key = self.api_key

        # allow OPENAI_BASE_URL via env
        base = os.getenv("OPENAI_BASE_URL")
        if base:
            # new client uses base_url attribute; older module uses api_base
            if self._client is not None and hasattr(self._client, "base_url"):
                try:
                    self._client.base_url = base.rstrip("/")
                except Exception:
                    pass
            else:
                openai.api_base = base.rstrip("/")

        # prefer settings value for model and timeout
        self.model = getattr(settings, "OPENAI_MODEL", "gpt-3.5-turbo")
        self.timeout = int(getattr(settings, "REQUEST_TIMEOUT_MS", 8000)) / 1000.0
        self.max_retries = int(getattr(settings, "MAX_RETRIES", 2))
        self._jitter = (0.05, 0.25)

    async def _call_new_client(self, messages, max_tokens):
        # new OpenAI client v2: client.chat.completions.create / .acreate
        chat_obj = getattr(self._client, "chat", None)
        if not chat_obj:
            raise RuntimeError("OpenAI client does not expose chat API")

        completions = getattr(chat_obj, "completions", None)
        if not completions:
            raise RuntimeError("OpenAI client does not expose chat.completions API")

        call = getattr(completions, "acreate", None) or getattr(completions, "create", None)
        if call is None:
            raise RuntimeError("OpenAI client has no create/acreate method for chat completions")

        if asyncio.iscoroutinefunction(call):
            return await call(model=self.model, messages=messages, max_tokens=max_tokens, temperature=0.2, timeout=self.timeout)
        else:
            # run sync call in thread to avoid blocking
            return await asyncio.to_thread(call, model=self.model, messages=messages, max_tokens=max_tokens, temperature=0.2, timeout=self.timeout)

    async def _call_legacy_module(self, messages, max_tokens):
        # legacy openai module: openai.ChatCompletion.acreate / create
        call = getattr(openai.ChatCompletion, "acreate", None) or getattr(openai.ChatCompletion, "create", None)
        if call is None:
            raise RuntimeError("openai.ChatCompletion missing create/acreate")
        if asyncio.iscoroutinefunction(call):
            return await call(model=self.model, messages=messages, max_tokens=max_tokens, temperature=0.2, request_timeout=self.timeout)
        else:
            return await asyncio.to_thread(call, model=self.model, messages=messages, max_tokens=max_tokens, temperature=0.2, request_timeout=self.timeout)

    async def call_llm(self, prompt: str, lang: str, max_tokens: int, tone: str) -> Dict[str, Any]:
        """
        Call OpenAI Chat Completions (v2 client when available). Returns normalized dict:
          { summary, usage: {...}, model, latency_ms }
        Retries on rate limits / 5xx and raises last exception on failure.
        """
        system_prompt = "You are a concise summarization assistant. Produce a short, well-formed summary."
        user_prompt = (
            f"Language: {lang}\nTone: {tone}\nMax tokens: {max_tokens}\n\n"
            f"Summarize the following text:\n\n{prompt}"
        )

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

        attempt = 0
        start_ts = time.perf_counter()
        last_exc: Optional[Exception] = None

        while attempt <= self.max_retries:
            try:
                if self._client is not None:
                    resp = await self._call_new_client(messages, max_tokens)
                else:
                    resp = await self._call_legacy_module(messages, max_tokens)

                # normalize response (dict-like or object)
                if hasattr(resp, "to_dict"):
                    body = resp.to_dict()
                elif isinstance(resp, dict):
                    body = resp
                else:
                    # try getattr access for response-like objects
                    try:
                        body = {
                            "choices": getattr(resp, "choices", []),
                            "usage": getattr(resp, "usage", {}),
                            "model": getattr(resp, "model", self.model),
                        }
                    except Exception:
                        body = {}

                choices = body.get("choices", []) or []
                content = ""
                if choices:
                    first = choices[0]
                    # first may be dict-like or object
                    if isinstance(first, dict):
                        msg = first.get("message") or {}
                        if isinstance(msg, dict):
                            content = msg.get("content") or first.get("text", "") or ""
                        else:
                            content = first.get("text", "") or ""
                    else:
                        # object-like
                        msg = getattr(first, "message", None)
                        if isinstance(msg, dict):
                            content = msg.get("content", "") or ""
                        else:
                            content = getattr(first, "text", "") or ""

                usage = body.get("usage", {}) or {}
                model_used = body.get("model", self.model)

                latency_ms = int((time.perf_counter() - start_ts) * 1000)
                return {
                    "summary": (content or "").strip(),
                    "usage": {
                        "prompt_tokens": int(usage.get("prompt_tokens", 0)),
                        "completion_tokens": int(usage.get("completion_tokens", 0)),
                        "total_tokens": int(usage.get("total_tokens", 0)),
                    },
                    "model": model_used,
                    "latency_ms": latency_ms,
                }

            except Exception as e:
                last_exc = e
                # determine status / retryable
                retryable = False
                # Rate limit errors
                if RateLimitError and isinstance(e, RateLimitError):
                    retryable = True
                # OpenAI APIError may have http_status attribute
                status = getattr(e, "http_status", None) or getattr(getattr(e, "response", None), "status_code", None)
                if status and 500 <= int(status) < 600:
                    retryable = True

                if retryable and attempt < self.max_retries:
                    backoff = (2 ** attempt) + random.uniform(*self._jitter)
                    await asyncio.sleep(backoff)
                    attempt += 1
                    continue
                raise

        if last_exc:
            raise last_exc
        raise RuntimeError("LLM call failed without a specific exception")

    async def list_models(self) -> Dict[str, Any]:
        """
        Lightweight probe for health checks. Returns OpenAI /models response.
        """
        # prefer new client models.list / alist
        try:
            if self._client is not None:
                m = getattr(self._client, "models", None)
                if not m:
                    raise RuntimeError("client has no models API")
                call = getattr(m, "alist", None) or getattr(m, "list", None)
                if call is None:
                    raise RuntimeError("models API has no list method")
                if asyncio.iscoroutinefunction(call):
                    resp = await call()
                else:
                    resp = await asyncio.to_thread(call)
            else:
                call = getattr(openai.Model, "alist", None) or getattr(openai.Model, "list", None)
                if call is None:
                    raise RuntimeError("openai.Model has no list method")
                if asyncio.iscoroutinefunction(call):
                    resp = await call()
                else:
                    resp = await asyncio.to_thread(call)

            if hasattr(resp, "to_dict"):
                return resp.to_dict()
            if isinstance(resp, dict):
                return resp
            # try simple conversion
            return {"raw": str(resp)}
        except Exception as e:
            print(e)
            raise

    async def ping(self) -> bool:
        """
        Quick health probe: try listing models with a short timeout.
        """
        try:
            await asyncio.wait_for(self.list_models(), timeout=3.0)
            return True
        except Exception:
            return False
