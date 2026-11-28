from fastapi.testclient import TestClient
from main import app, settings, configured_models
from knowledge import chunk_text, extract_document_text, UnsupportedDocument
from builtin_knowledge import search_builtin, load_passages
from research_orchestrator import build_plan
from tool_executor import execute_selected_tools
import asyncio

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



def test_shared_core_knowledge_is_planned_for_every_chat():
    plan = build_plan("Explain how an algorithm works.", use_knowledge=False)
    knowledge_tools = [item for item in plan["tool_plan"] if item["id"] == "knowledge_base"]
    assert len(knowledge_tools) == 1
    assert "read_shared_core_knowledge" in knowledge_tools[0]["permissions"]


def test_private_library_requires_explicit_opt_in():
    plan = build_plan("Explain how an algorithm works.", use_knowledge=False)
    tool = next(item for item in plan["tool_plan"] if item["id"] == "knowledge_base")
    assert "read_own_knowledge" in tool["permissions"]
    assert "private user documents are accessed only when Use my library is enabled" in tool["reason"]


def test_scratch_training_corpus_is_loaded_into_nova_core():
    passages = load_passages()
    assert any("algorithms-and-data-structures.md" in row["filename"] for row in passages)
    assert any("ai-evaluation-and-dataset-governance.md" in row["filename"] for row in passages)


def test_core_retrieval_returns_original_scratch_corpus():
    rows = search_builtin("Big O complexity algorithms hash table data structures", limit=10)
    assert rows
    assert any("algorithms-and-data-structures.md" in row["filename"] for row in rows)
    assert all(row["permission_scope"] == "shared_core" for row in rows)



def test_shared_core_runs_without_private_library_access_by_default(monkeypatch):
    class FakeRequest:
        headers = {"authorization": "Bearer test-session"}

    query = "Explain algorithms and data structures."
    plan = build_plan(query, use_knowledge=False)
    sources, audit = asyncio.run(execute_selected_tools(FakeRequest(), plan, query, False))
    knowledge_audit = next(item for item in audit if item["tool_id"] == "knowledge_base")
    assert sources
    assert knowledge_audit["scope"] == "shared_core_only"
    assert knowledge_audit["private_library_accessed"] is False
    assert knowledge_audit["user_opt_in"] is False
