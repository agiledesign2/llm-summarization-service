from typing import Any
import asyncio
import logging
from fastapi import APIRouter, HTTPException, Depends
from pydantic import BaseModel

from app.core.auth import get_api_key
from app.services.fallback import FallbackSummarizer
from app.services.llm_client import LLMClient
from app.services.summarizer import Summarizer as ServiceSummarizer, SummarizeRequest as ServiceSummarizeRequest
from app.api.v1.decorators import rate_limit, cache

router = APIRouter()

class SummarizeRequest(BaseModel):
    text: str
    lang: str = "auto"
    max_tokens: int = 100
    tone: str = "neutral"

class SummarizeResponse(BaseModel):
    summary: str
    usage: dict
    model: str
    latency_ms: int

@router.post("/summarize", response_model=SummarizeResponse)
@rate_limit
@cache
async def summarize(request: SummarizeRequest, api_key: str = Depends(get_api_key)):
    try:
        # build clients/services with explicit dependencies
        llm = LLMClient()
        fallback = FallbackSummarizer()
        summarizer = ServiceSummarizer(llm, fallback)

        svc_req = ServiceSummarizeRequest(
            text=request.text,
            lang=request.lang,
            max_tokens=request.max_tokens,
            tone=request.tone
        )

        svc_resp = await summarizer.summarize(svc_req)

        return SummarizeResponse(
            summary=svc_resp.summary,
            usage=svc_resp.usage,
            model=svc_resp.model,
            latency_ms=svc_resp.latency_ms
        )
    except Exception as e:
        logging.exception("Error in /v1/summarize handler")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/healthz")
#@rate_limit
#@cache
async def health_check():
    """
    Health check that verifies service is up and attempts a lightweight probe
    of the primary LLM provider. Returns:
      - status: "ok" if provider reachable, otherwise "degraded"
      - dependencies: {"llm_provider": "connected"|"disconnected"}
    The probe will try common probe methods on the LLM client (ping/list_models)
    and times out quickly to avoid delaying the response.
    """
    provider_status = "disconnected"
    status = "degraded"

    try:
        # Import/lazy-init client
        client = LLMClient()
    except Exception as e:
        logging.exception("Failed to initialize LLMClient for health check")
        return {"status": status, "dependencies": {"llm_provider": provider_status}}

    try:
        probe_coro = None
        # Prefer lightweight probe methods implemented by the client
        for method_name in ("ping", "list_models"):
            if hasattr(client, method_name):
                method = getattr(client, method_name)
                logging.debug("Using %s() for LLM probe", method_name)
                if asyncio.iscoroutinefunction(method):
                    probe_coro = method()
                else:
                    async def _sync_wrapper(fn: Any):
                        return fn()
                    probe_coro = _sync_wrapper(method)
                break

        if probe_coro is None:
            logging.warning("No probe method available on LLMClient; reporting degraded")
            return {"status": status, "dependencies": {"llm_provider": provider_status}}

        try:
            result = await asyncio.wait_for(probe_coro, timeout=3.0)
            # consider connected if probe returns truthy or succeeds
            if result is None or result is False:
                provider_status = "disconnected"
                status = "degraded"
                logging.warning("LLM probe returned falsy result: %s", result)
            else:
                provider_status = "connected"
                status = "ok"
                logging.info("LLM probe succeeded")
        except asyncio.TimeoutError:
            provider_status = "disconnected"
            status = "degraded"
            logging.warning("LLM probe timed out after 3s")

    except Exception:
        provider_status = "disconnected"
        status = "degraded"
        logging.exception("Unexpected error during health check probe")

    return {"status": status, "dependencies": {"llm_provider": provider_status}}
