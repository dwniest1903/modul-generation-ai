from unittest.mock import AsyncMock, patch
from fastapi.testclient import TestClient
from src.main import app


def test_health():
    with TestClient(app) as client:
        response = client.get("/health")
        assert response.status_code == 200
        assert response.json()["status"] in ("ok", "degraded")
        assert "ollama" in response.json()["checks"]


def test_metrics():
    with TestClient(app) as client:
        response = client.get("/metrics")
        assert response.status_code == 200
        data = response.json()
        assert "uptime_seconds" in data
        assert "requests_total" in data


def test_chat_missing_auth():
    with TestClient(app) as client:
        response = client.post("/v1/chat", json={"messages": [{"role": "user", "content": "hi"}]})
        assert response.status_code in (401, 403)  # missing X-API-Key header


def test_chat_invalid_model():
    with TestClient(app) as client:
        response = client.post(
            "/v1/chat",
            headers={"X-API-Key": "dev-key-123"},
            json={"messages": [{"role": "user", "content": "hi"}], "model": "gpt-9000"},
        )
        assert response.status_code == 422  # pydantic validation error


def test_chat_success_mocked():
    mock_result = {
        "text": "Angklung berasal dari Jawa Barat.",
        "input_tokens": 12,
        "output_tokens": 8,
    }
    with patch("src.routers.chat.generate_chat_with_usage", new=AsyncMock(return_value=mock_result)):
        with TestClient(app) as client:
            response = client.post(
                "/v1/chat",
                headers={"X-API-Key": "dev-key-123"},
                json={
                    "messages": [{"role": "user", "content": "Sebutkan alat musik Jawa Barat"}],
                    "model": "qwen2.5:1.5b",
                    "session_id": "pytest_session",
                },
            )
            assert response.status_code == 200
            data = response.json()
            assert data["response"] == "Angklung berasal dari Jawa Barat."
            assert data["input_tokens"] == 12
            assert data["output_tokens"] == 8
