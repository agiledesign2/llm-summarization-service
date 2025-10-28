from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)

def test_summarize_valid_request():
    response = client.post(
        "/v1/summarize",
        json={
            "text": "This is a test text for summarization.",
            "lang": "en",
            "max_tokens": 100,
            "tone": "neutral"
        },
        headers={"Authorization": "Bearer key_one"}
    )
    assert response.status_code == 200
    assert "summary" in response.json()
    assert "usage" in response.json()
    assert "model" in response.json()
    assert "latency_ms" in response.json()

def test_summarize_invalid_request():
    response = client.post(
        "/v1/summarize",
        json={
            "text": "",
            "lang": "en",
            "max_tokens": 100,
            "tone": "neutral"
        },
        headers={"Authorization": "Bearer key_one"}
    )
    assert response.status_code == 400

def test_health_check():
    response = client.get("/v1/healthz")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"

def test_unauthorized_access():
    response = client.post(
        "/v1/summarize",
        json={
            "text": "This is a test text for summarization.",
            "lang": "en",
            "max_tokens": 100,
            "tone": "neutral"
        },
        headers={"Authorization": "Bearer invalid_key"}
    )
    assert response.status_code == 401

def test_summarize_with_fallback():
    response = client.post(
        "/v1/summarize",
        json={
            "text": "This is a test text for summarization that exceeds the character limit" * 1000,
            "lang": "en",
            "max_tokens": 100,
            "tone": "neutral"
        },
        headers={"Authorization": "Bearer key_one"}
    )
    assert response.status_code == 200
    assert response.json()["model"].startswith("fallback:")