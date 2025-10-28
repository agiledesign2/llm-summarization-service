import time
import pytest
from app.services.summarizer import Summarizer
from app.services.fallback import FallbackSummarizer

@pytest.fixture
def summarizer():
    return Summarizer()

@pytest.fixture
def fallback_summarizer():
    return FallbackSummarizer()

def test_summarizer_success(summarizer):
    text = "This is a test input text for summarization."
    lang = "en"
    max_tokens = 100
    tone = "neutral"
    
    response = summarizer.summarize(text=text, lang=lang, max_tokens=max_tokens, tone=tone)
    
    assert isinstance(response, dict)
    assert "summary" in response
    assert "usage" in response
    assert "model" in response
    assert "latency_ms" in response

def test_fallback_summarizer_success(fallback_summarizer):
    text = "This is a test input text for fallback summarization."
    
    response = fallback_summarizer.summarize(text)
    
    assert isinstance(response, dict)
    assert "summary" in response
    assert response["model"] == "fallback:textrank"  # Assuming fallback model is TextRank

def test_summarizer_invalid_input(summarizer):
    text = ""  # Invalid input: empty text
    lang = "en"
    max_tokens = 100
    tone = "neutral"
    
    with pytest.raises(ValueError):
        summarizer.summarize(text=text, lang=lang, max_tokens=max_tokens, tone=tone)

def test_fallback_summarizer_invalid_input(fallback_summarizer):
    text = ""  # Invalid input: empty text
    
    with pytest.raises(ValueError):
        fallback_summarizer.summarize(text)
        
from app.services.fallback import FallbackSummarizer
from app.services.summarizer import Summarizer, SummarizeRequest

@pytest.mark.asyncio
async def test_fallback_latency_is_under_500ms():
    text = "This is sentence one. This is sentence two. " * 50  # reasonably sized input
    fallback = FallbackSummarizer()

    start = time.perf_counter()
    summary = fallback.summarize(text, max_tokens=100)
    duration_ms = (time.perf_counter() - start) * 1000

    assert isinstance(summary, str)
    # Allow small margin but assert under 500ms as PRD requires
    assert duration_ms < 500, f"fallback too slow: {duration_ms:.1f}ms"

@pytest.mark.asyncio
async def test_summarizer_uses_fallback_on_llm_failure():
    # Fake llm_client that raises
    class FakeLLMClient:
        async def generate_summary(self, request):
            raise Exception("simulated LLM failure")

    # Fake fallback service
    class FakeFallback:
        def summarize(self, text, max_tokens=100):
            return "fallback summary text"

    fake_llm = FakeLLMClient()
    fake_fallback = FakeFallback()

    summ = Summarizer(fake_llm, fake_fallback)
    req = SummarizeRequest(text="some text to summarize", lang="auto", max_tokens=50, tone="neutral")

    resp = await summ.summarize(req)

    assert resp.model == "fallback:textrank"
    assert resp.summary == "fallback summary text"
    assert resp.usage == {"prompt_tokens": 0, "completion_tokens": 0}
