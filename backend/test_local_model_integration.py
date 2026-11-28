import asyncio

from fastapi.testclient import TestClient

import main


class FakeResponse:
    def raise_for_status(self):
        return None

    def json(self):
        return {"choices": [{"message": {"content": "Local NOVA integration response."}}]}


def test_core_routes_chat_to_configured_local_openai_compatible_endpoint(monkeypatch):
    captured = {}

    class FakeAsyncClient:
        def __init__(self, *args, **kwargs):
            captured["timeout"] = kwargs.get("timeout")

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, traceback):
            return False

        async def post(self, url, headers, json):
            captured["url"] = url
            captured["headers"] = headers
            captured["body"] = json
            return FakeResponse()

    async def no_tools(request, plan, question, use_knowledge):
        return [], []

    async def no_persist(request, evaluation):
        return None

    monkeypatch.setattr(main.settings, "nova_model_backend", "local")
    monkeypatch.setattr(main.settings, "nova_local_model_base_url", "http://127.0.0.1:8000/v1")
    monkeypatch.setattr(main.settings, "nova_local_model_name", "nova-scratch-test")
    monkeypatch.setattr(main.settings, "nova_local_model_api_key", "local-test-secret")
    monkeypatch.setattr(main, "execute_selected_tools", no_tools)
    monkeypatch.setattr(main, "persist_evaluation", no_persist)
    monkeypatch.setattr(main.httpx, "AsyncClient", FakeAsyncClient)

    response = TestClient(main.app).post(
        "/api/chat",
        json={"messages": [{"role": "user", "content": "Explain a variable in programming."}]},
    )

    assert response.status_code == 200, response.text
    assert response.json()["reply"] == "Local NOVA integration response."
    assert captured["url"] == "http://127.0.0.1:8000/v1/chat/completions"
    assert captured["headers"]["Authorization"] == "Bearer local-test-secret"
    assert captured["body"]["model"] == "nova-scratch-test"
    assert captured["body"]["max_tokens"] == main.settings.nova_max_output_tokens
    assert captured["body"]["messages"][0]["role"] == "system"
    assert captured["body"]["messages"][-1] == {
        "role": "user",
        "content": "Explain a variable in programming.",
    }
