from typing import Optional, Dict, Any
from pydantic import BaseModel
import logging

class SummarizeRequest(BaseModel):
    text: str
    lang: Optional[str] = "auto"
    max_tokens: Optional[int] = 100
    tone: Optional[str] = "neutral"

class SummarizeResponse(BaseModel):
    summary: str
    usage: Dict[str, int]
    model: str
    latency_ms: int

class Summarizer:
    def __init__(self, llm_client, fallback_service):
        self.llm_client = llm_client
        self.fallback_service = fallback_service

    async def summarize(self, request: SummarizeRequest) -> SummarizeResponse:
        try:
            # Call the primary LLM provider
            llm_response = await self.llm_client.generate_summary(request)
            return SummarizeResponse(
                summary=llm_response['summary'],
                usage={
                    "prompt_tokens": llm_response['usage']['prompt_tokens'],
                    "completion_tokens": llm_response['usage']['completion_tokens']
                },
                model=llm_response['model'],
                latency_ms=llm_response['latency_ms']
            )
        except Exception as e:
            logging.error(f"LLM call failed: {e}")
            # Fallback to extractive summarization
            fallback_summary = self.fallback_service.summarize(request.text)
            return SummarizeResponse(
                summary=fallback_summary,
                usage={"prompt_tokens": 0, "completion_tokens": 0},
                model="fallback:textrank",
                latency_ms=0  # Fallback latency can be measured if needed
            )