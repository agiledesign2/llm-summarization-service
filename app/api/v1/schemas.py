from pydantic import BaseModel
from typing import Optional

class SummarizeRequest(BaseModel):
    text: str
    lang: Optional[str] = "auto"
    max_tokens: Optional[int] = 100
    tone: Optional[str] = "neutral"

class SummarizeResponse(BaseModel):
    summary: str
    usage: dict
    model: str
    latency_ms: int