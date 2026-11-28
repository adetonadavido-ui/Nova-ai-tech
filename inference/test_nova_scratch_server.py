import pytest
from pydantic import ValidationError
import nova_scratch_server as server

def test_chat_request_requires_user_message():
    with pytest.raises(ValidationError):
        server.ChatRequest(model="nova-scratch", messages=[
            {"role": "assistant", "content": "Hello"}
        ])

def test_chat_request_enforces_combined_character_limit(monkeypatch):
    monkeypatch.setattr(server, "MAX_REQUEST_CHARS", 1000)
    with pytest.raises(ValidationError):
        server.ChatRequest(model="nova-scratch", messages=[
            {"role": "user", "content": "x" * 1001}
        ])

def test_chat_request_rejects_unknown_role():
    with pytest.raises(ValidationError):
        server.ChatRequest(model="nova-scratch", messages=[
            {"role": "developer", "content": "not allowed"}
        ])

def test_auth_requires_exact_bearer_scheme_and_secret(monkeypatch):
    monkeypatch.setattr(server, "API_KEY", "a" * 32)
    server.require_auth("Bearer " + "a" * 32)
    with pytest.raises(server.HTTPException) as error:
        server.require_auth("bearer " + "a" * 32)
    assert error.value.status_code == 401

def test_prompt_preserves_message_roles():
    messages = [
        server.Message(role="system", content="Follow policy"),
        server.Message(role="user", content="Hi"),
    ]
    prompt = server.make_prompt(messages)
    assert "<|system|>" in prompt
    assert "<|user|>" in prompt
    assert prompt.endswith("<|assistant|>\n")
