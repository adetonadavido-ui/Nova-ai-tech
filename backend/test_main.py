from fastapi.testclient import TestClient
from main import app, settings

client = TestClient(app)


def test_health_is_available():
    response = client.get("/api/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_chat_requires_provider_configuration(monkeypatch):
    monkeypatch.setattr(settings, "nova_ai_api_key", "")
    monkeypatch.setattr(settings, "nova_ai_model", "")
    response = client.post("/api/chat", json={"messages": [{"role": "user", "content": "Hello"}]})
    assert response.status_code == 503


def test_chat_rejects_empty_history():
    response = client.post("/api/chat", json={"messages": []})
    assert response.status_code == 422
