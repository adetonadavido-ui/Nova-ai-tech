"""NOVA AI API — secure, provider-agnostic chat foundation."""
from collections import defaultdict, deque
from time import time
from typing import Literal

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")
    nova_ai_api_key: str = ""
    nova_ai_base_url: str = "https://api.openai.com/v1"
    nova_ai_model: str = ""
    nova_allowed_origins: str = "http://localhost:5500,http://127.0.0.1:5500"
    nova_rate_limit: int = 20
    nova_rate_window_seconds: int = 60
    nova_max_history_messages: int = 20
    nova_max_message_chars: int = 8000
    nova_max_output_tokens: int = 1200


settings = Settings()
app = FastAPI(title="NOVA AI API", version="0.1.0", description="Secure API foundation for NOVA AI.")
origins = [item.strip() for item in settings.nova_allowed_origins.split(",") if item.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)

# Simple per-process protection for the starter. Use shared Redis-backed limiting in production.
_requests: dict[str, deque[float]] = defaultdict(deque)


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=8000)


class ChatRequest(BaseModel):
    messages: list[ChatMessage] = Field(min_length=1, max_length=20)


class ChatResponse(BaseModel):
    reply: str
    model: str


SYSTEM_PROMPT = (
    "You are NOVA, the helpful AI assistant by NovaTech. "
    "Be accurate, clear, respectful, and transparent about uncertainty. "
    "Explain difficult ideas step by step, adapt to the user's level, and never claim "
    "to have performed actions or accessed information you have not. "
    "For coding, prefer secure, maintainable solutions and explain important trade-offs."
)


def enforce_rate_limit(client_key: str) -> None:
    now = time()
    window = settings.nova_rate_window_seconds
    bucket = _requests[client_key]
    while bucket and now - bucket[0] > window:
        bucket.popleft()
    if len(bucket) >= settings.nova_rate_limit:
        raise HTTPException(status_code=429, detail="Too many requests. Please wait a moment and try again.")
    bucket.append(now)


@app.get("/api/health")
async def health():
    return {"status": "ok", "service": "nova-ai-api", "version": app.version}


@app.post("/api/chat", response_model=ChatResponse)
async def chat(payload: ChatRequest, request: Request):
    client_key = request.client.host if request.client else "unknown"
    enforce_rate_limit(client_key)

    if not settings.nova_ai_api_key or not settings.nova_ai_model:
        raise HTTPException(
            status_code=503,
            detail="NOVA's AI provider is not configured yet. Add the API key and model in the server environment."
        )

    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for message in payload.messages[-settings.nova_max_history_messages:]:
        content = message.content.strip()
        if not content:
            continue
        if len(content) > settings.nova_max_message_chars:
            raise HTTPException(status_code=413, detail="A message is too long.")
        messages.append({"role": message.role, "content": content})

    if not any(item["role"] == "user" for item in messages):
        raise HTTPException(status_code=400, detail="At least one user message is required.")

    url = settings.nova_ai_base_url.rstrip("/") + "/chat/completions"
    headers = {"Authorization": f"Bearer {settings.nova_ai_api_key}", "Content-Type": "application/json"}
    body = {
        "model": settings.nova_ai_model,
        "messages": messages,
        "max_tokens": settings.nova_max_output_tokens,
        "temperature": 0.4,
    }
    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(45.0, connect=10.0)) as client:
            response = await client.post(url, headers=headers, json=body)
            response.raise_for_status()
            data = response.json()
        reply = data["choices"][0]["message"]["content"]
        if not isinstance(reply, str) or not reply.strip():
            raise ValueError("Empty model response")
        return ChatResponse(reply=reply.strip(), model=settings.nova_ai_model)
    except httpx.TimeoutException:
        raise HTTPException(status_code=504, detail="The AI provider took too long to respond. Please try again.")
    except httpx.HTTPStatusError as exc:
        # Do not expose provider response bodies, credentials, or internal details to clients.
        status = exc.response.status_code
        if status == 429:
            raise HTTPException(status_code=503, detail="The AI service is busy. Please try again shortly.")
        raise HTTPException(status_code=502, detail="NOVA could not get a response from its AI provider.")
    except (KeyError, IndexError, TypeError, ValueError):
        raise HTTPException(status_code=502, detail="NOVA received an invalid response from its AI provider.")
    except httpx.RequestError:
        raise HTTPException(status_code=502, detail="NOVA could not connect to its AI provider.")
