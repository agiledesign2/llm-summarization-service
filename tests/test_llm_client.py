import pytest
import httpx

from app.services.llm_client import LLMClient

class FakeResponse:
    def __init__(self, status_code, json_data=None, raise_request=False):
        self.status_code = status_code
        self._json = json_data or {}
        self._raise_request = raise_request

    def raise_for_status(self):
        if self.status_code >= 400:
            # raise an HTTPStatusError similar to httpx
            raise httpx.HTTPStatusError("HTTP error", request=None, response=self)

    def json(self):
        return self._json

class FakeAsyncClient:
    def __init__(self, responses):
        # responses: list of FakeResponse or exceptions to raise
        self._responses = list(responses)
        self.post_calls = 0

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        pass

    async def post(self, url, json, headers, timeout):
        self.post_calls += 1
        resp = self._responses.pop(0)
        if isinstance(resp, Exception):
            raise resp
        return resp

@pytest.mark.asyncio
async def test_llmclient_retries_on_429_then_succeeds(monkeypatch):
    # Ensure env var for provider url
    monkeypatch.setenv("LLM_PROVIDER_URL", "http://fake-llm")
    monkeypatch.setenv("PROVIDER_API_KEY", "fake")
    monkeypatch.setenv("REQUEST_TIMEOUT_MS", "3000")

    # prepare responses: two 429s then a 200 with json
    responses = [
        FakeResponse(429, {"error": "too many requests"}),
        FakeResponse(502, {"error": "bad gateway"}),
        FakeResponse(200, {"summary": "ok", "usage": {"prompt_tokens":1,"completion_tokens":2}, "model":"gpt-test", "latency_ms":123})
    ]

    # monkeypatch httpx.AsyncClient to return our FakeAsyncClient with prepared responses
    def fake_client_factory(*args, **kwargs):
        return FakeAsyncClient(responses.copy())

    monkeypatch.setattr(httpx, "AsyncClient", fake_client_factory)

    # monkeypatch time.sleep to avoid real waiting during backoff
    monkeypatch.setattr("time.sleep", lambda s: None)

    client = LLMClient()
    result = await client.call_llm(prompt="p", lang="en", max_tokens=10, tone="neutral")

    assert result["summary"] == "ok"
    assert result["model"] == "gpt-test"

@pytest.mark.asyncio
async def test_llmclient_raises_after_retries(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER_URL", "http://fake-llm")
    monkeypatch.setenv("PROVIDER_API_KEY", "fake")
    monkeypatch.setenv("REQUEST_TIMEOUT_MS", "3000")

    # All responses are failures
    responses = [
        FakeResponse(500),
        FakeResponse(500),
        FakeResponse(500),
    ]

    def fake_client_factory(*args, **kwargs):
        return FakeAsyncClient(responses.copy())

    monkeypatch.setattr(httpx, "AsyncClient", fake_client_factory)
    monkeypatch.setattr("time.sleep", lambda s: None)

    client = LLMClient()

    with pytest.raises(httpx.HTTPStatusError):
        await client.call_llm(prompt="p", lang="en", max_tokens=10, tone="neutral")
