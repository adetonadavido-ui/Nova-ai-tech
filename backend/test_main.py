from fastapi.testclient import TestClient
from main import app, settings, configured_models
from knowledge import chunk_text, extract_document_text, UnsupportedDocument

client = TestClient(app)


def test_health_is_available():
    response = client.get("/api/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_models_only_expose_server_allowlist(monkeypatch):
    monkeypatch.setattr(settings, "nova_ai_model", "model-a")
    monkeypatch.setattr(settings, "nova_ai_models", "model-a,model-b")
    assert configured_models() == ["model-a", "model-b"]
    response = client.get("/api/models")
    assert response.status_code == 200
    assert response.json()["models"][0]["id"] == "model-a"

def test_chat_requires_provider_configuration(monkeypatch):
    monkeypatch.setattr(settings, "nova_ai_api_key", "")
    monkeypatch.setattr(settings, "nova_ai_model", "")
    monkeypatch.setattr(settings, "nova_ai_models", "")
    response = client.post("/api/chat", json={"messages": [{"role": "user", "content": "Hello"}]})
    assert response.status_code == 503


def test_chat_rejects_model_outside_allowlist(monkeypatch):
    monkeypatch.setattr(settings, "nova_ai_api_key", "test-key")
    monkeypatch.setattr(settings, "nova_ai_model", "model-a")
    monkeypatch.setattr(settings, "nova_ai_models", "model-a")
    response = client.post("/api/chat", json={"model": "not-enabled", "messages": [{"role": "user", "content": "Hello"}]})
    assert response.status_code == 400


def test_chat_rejects_empty_history():
    response = client.post("/api/chat", json={"messages": []})
    assert response.status_code == 422


def test_knowledge_status_is_honest_until_storage_is_connected():
    data = client.get("/api/knowledge/status").json()
    assert data["upload_enabled"] is False


def test_chunk_text_returns_overlapping_sections():
    source = " ".join(f"word{i}" for i in range(500))
    chunks = chunk_text(source, chunk_size=300, overlap=40)
    assert len(chunks) > 1
    assert all(chunks)


def test_plain_text_extraction_and_unsupported_format():
    assert extract_document_text("notes.txt", b"  Hello\n\nNOVA  ") == "Hello\nNOVA"
    try:
        extract_document_text("archive.zip", b"data")
    except UnsupportedDocument:
        pass
    else:
        raise AssertionError("Unsupported file type was accepted")
