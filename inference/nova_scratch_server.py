"""Authenticated OpenAI-compatible serving for trusted NOVA-Scratch checkpoints."""
from __future__ import annotations
import hashlib
import json
import os
import secrets
import time
import uuid
from pathlib import Path
from typing import Any

import torch
from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel, Field, model_validator
from training.nova_tokenizer import NOVATokenizer
from training.nova_bpe_tokenizer import NOVABPETokenizer
from training.nova_transformer import NOVATransformer, NOVATransformerConfig

CHECKPOINT_DIR = Path(os.getenv("NOVA_CHECKPOINT_DIR", "/models/nova-scratch"))
API_KEY = os.getenv("NOVA_INFERENCE_API_KEY", "")
MODEL_ID = os.getenv("NOVA_MODEL_ID", "nova-scratch")
EXPECTED_CHECKPOINT_SHA256 = os.getenv("NOVA_CHECKPOINT_SHA256", "").strip().lower()
MAX_REQUEST_CHARS = int(os.getenv("NOVA_MAX_REQUEST_CHARS", "24000"))
MAX_CONTEXT_MESSAGES = int(os.getenv("NOVA_MAX_CONTEXT_MESSAGES", "32"))
MIN_GENERATION_TOKENS = int(os.getenv("NOVA_MIN_GENERATION_TOKENS", "4"))
if MAX_REQUEST_CHARS < 1000 or MAX_REQUEST_CHARS > 200000:
    raise RuntimeError("NOVA_MAX_REQUEST_CHARS must be between 1000 and 200000.")
if MAX_CONTEXT_MESSAGES < 1 or MAX_CONTEXT_MESSAGES > 64:
    raise RuntimeError("NOVA_MAX_CONTEXT_MESSAGES must be between 1 and 64.")
if MIN_GENERATION_TOKENS < 0 or MIN_GENERATION_TOKENS > 32:
    raise RuntimeError("NOVA_MIN_GENERATION_TOKENS must be between 0 and 32.")

if torch.cuda.is_available():
    DEVICE = torch.device("cuda")
elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
else:
    DEVICE = torch.device("cpu")

app = FastAPI(title="NOVA Scratch Inference", version="0.2.0")
model = None
tokenizer = None
config = None
eos_id = None
checkpoint_sha256 = None
tokenizer_sha256 = None
loaded_at = None

def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

@app.on_event("startup")
def load_checkpoint():
    global model, tokenizer, config, eos_id, checkpoint_sha256, tokenizer_sha256, loaded_at
    if not API_KEY:
        raise RuntimeError("NOVA_INFERENCE_API_KEY must be configured.")
    if len(API_KEY) < 24:
        raise RuntimeError("NOVA_INFERENCE_API_KEY must contain at least 24 characters.")
    checkpoint_path = (CHECKPOINT_DIR / "best.pt").resolve()
    tokenizer_path = (CHECKPOINT_DIR / "tokenizer.json").resolve()
    if not checkpoint_path.is_file() or not tokenizer_path.is_file():
        raise RuntimeError("Checkpoint best.pt and tokenizer.json are required.")
    checkpoint_sha256 = sha256_file(checkpoint_path)
    tokenizer_sha256 = sha256_file(tokenizer_path)
    if EXPECTED_CHECKPOINT_SHA256 and not secrets.compare_digest(
        checkpoint_sha256, EXPECTED_CHECKPOINT_SHA256
    ):
        raise RuntimeError("Checkpoint SHA-256 does not match NOVA_CHECKPOINT_SHA256.")
    # This format includes Python/NumPy training state. Only load trusted local
    # artifacts produced by NOVA; never accept checkpoint uploads over HTTP.
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if not isinstance(state, dict) or not isinstance(state.get("config"), dict):
        raise RuntimeError("Invalid NOVA checkpoint structure.")
    architecture_version = state.get("architecture_version")
    if architecture_version not in (None, "nova-decoder-v1"):
        raise RuntimeError(f"Unsupported NOVA architecture version: {architecture_version}")
    config = NOVATransformerConfig(**state["config"])
    tokenizer_data = json.loads(tokenizer_path.read_text(encoding="utf-8"))
    if tokenizer_data.get("format") == "nova-byte-bpe-v1":
        tokenizer = NOVABPETokenizer.from_file(tokenizer_path)
        loaded_tokenizer_type = "bpe"
    elif tokenizer_data.get("format") == "nova-word-v1":
        tokenizer = NOVATokenizer.from_file(tokenizer_path)
        loaded_tokenizer_type = "word"
    else:
        raise RuntimeError("Unsupported NOVA tokenizer format.")
    if tokenizer.get_vocab_size() != config.vocab_size:
        raise RuntimeError("Checkpoint vocabulary size does not match tokenizer.")
    checkpoint_tokenizer_type = state.get("training_args", {}).get("tokenizer_type", "word")
    if checkpoint_tokenizer_type != loaded_tokenizer_type:
        raise RuntimeError("Checkpoint tokenizer type does not match tokenizer.json.")
    special_tokens = tokenizer.vocab if loaded_tokenizer_type == "word" else tokenizer.special_to_id
    if "<|bos|>" not in special_tokens:
        raise RuntimeError("Tokenizer is missing the required BOS token.")
    eos_id = tokenizer.token_to_id("<|eos|>")
    if eos_id is None:
        raise RuntimeError("Tokenizer is missing the required EOS token.")
    candidate = NOVATransformer(config)
    candidate.load_state_dict(state["model_state_dict"], strict=True)
    model = candidate.to(DEVICE).eval()
    loaded_at = int(time.time())

def require_auth(authorization: str | None):
    supplied = authorization[7:].strip() if authorization and authorization.startswith("Bearer ") else ""
    if not API_KEY or not secrets.compare_digest(supplied, API_KEY):
        raise HTTPException(status_code=401, detail="Invalid bearer token.")

@app.get("/health")
def health():
    return {
        "status": "ok" if model is not None and tokenizer is not None else "loading",
        "service": "nova-scratch-inference",
        "model": MODEL_ID,
        "device": DEVICE.type,
        "checkpoint_sha256": checkpoint_sha256,
    }

@app.get("/ready")
def readiness():
    if model is None or tokenizer is None:
        raise HTTPException(status_code=503, detail="NOVA checkpoint is not loaded.")
    return {"ready": True, "model": MODEL_ID, "device": DEVICE.type,
            "checkpoint_sha256": checkpoint_sha256, "tokenizer_sha256": tokenizer_sha256,
            "loaded_at_unix": loaded_at}

@app.get("/v1/models")
def models(authorization: str | None = Header(default=None)):
    require_auth(authorization)
    return {"object": "list", "data": [{"id": MODEL_ID, "object": "model", "owned_by": "novatech"}]}

class Message(BaseModel):
    role: str = Field(pattern="^(system|user|assistant)$")
    content: str = Field(min_length=1, max_length=12000)

class ChatRequest(BaseModel):
    model: str = Field(min_length=1, max_length=120)
    messages: list[Message] = Field(min_length=1, max_length=64)
    max_tokens: int = Field(default=128, ge=1, le=1200)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    top_p: float = Field(default=0.9, gt=0.0, le=1.0)

    @model_validator(mode="after")
    def validate_request_size(self):
        if len(self.messages) > MAX_CONTEXT_MESSAGES:
            raise ValueError(f"At most {MAX_CONTEXT_MESSAGES} messages are allowed.")
        total = sum(len(item.content) for item in self.messages)
        if total > MAX_REQUEST_CHARS:
            raise ValueError(f"Combined message content exceeds {MAX_REQUEST_CHARS} characters.")
        if not any(item.role == "user" for item in self.messages):
            raise ValueError("At least one user message is required.")
        return self

def make_prompt(messages: list[Message]) -> str:
    parts = [f"<|{item.role}|>\n{item.content.strip()}\n" for item in messages]
    parts.append("<|assistant|>\n")
    return "\n".join(parts)

@torch.inference_mode()
def generate(prompt: str, max_tokens: int, temperature: float, top_p: float) -> str:
    bos_id = tokenizer.token_to_id("<|bos|>")
    ids = [bos_id, *tokenizer.encode(prompt)]
    ids = ids[-config.context_length:]
    input_ids = torch.tensor([ids], dtype=torch.long, device=DEVICE)
    output = []
    blocked_ids = [
        tokenizer.token_to_id(token)
        for token in ("<|pad|>", "<|bos|>", "<|unk|>", "<|system|>", "<|user|>", "<|assistant|>")
    ]
    blocked_ids = [token_id for token_id in blocked_ids if token_id is not None and token_id != eos_id]
    for _ in range(max_tokens):
        context = input_ids[:, -config.context_length:]
        logits = model(context)[:, -1, :].float()
        if blocked_ids:
            logits[:, blocked_ids] = float("-inf")
        # Do not let an untrained checkpoint terminate before emitting any
        # response tokens. This only prevents immediate EOS; it cannot make
        # the generated text correct or coherent.
        if len(output) < MIN_GENERATION_TOKENS and eos_id is not None:
            logits[:, eos_id] = float("-inf")
        if temperature <= 0:
            next_id = torch.argmax(logits, dim=-1, keepdim=True)
        else:
            logits = logits / max(temperature, 1e-5)
            sorted_logits, sorted_indices = torch.sort(logits, descending=True)
            sorted_probs = torch.softmax(sorted_logits, dim=-1)
            cumulative = sorted_probs.cumsum(dim=-1)
            remove = cumulative - sorted_probs >= top_p
            sorted_logits[remove] = float("-inf")
            filtered = torch.full_like(logits, float("-inf"))
            filtered.scatter_(1, sorted_indices, sorted_logits)
            probs = torch.softmax(filtered, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)
        token = int(next_id.item())
        if token == eos_id:
            break
        output.append(token)
        input_ids = torch.cat([input_ids, next_id], dim=1)
    return tokenizer.decode(output).strip()

@app.post("/v1/chat/completions")
def chat(payload: ChatRequest, authorization: str | None = Header(default=None)):
    require_auth(authorization)
    if model is None or tokenizer is None:
        raise HTTPException(status_code=503, detail="NOVA model is not loaded.")
    if payload.model != MODEL_ID:
        raise HTTPException(status_code=404, detail="Requested model ID is not served.")
    prompt = make_prompt(payload.messages)
    started = time.time()
    try:
        answer = generate(prompt, payload.max_tokens, payload.temperature, payload.top_p)
    except (RuntimeError, ValueError) as error:
        raise HTTPException(status_code=500, detail="NOVA inference failed safely.") from error
    prompt_tokens = len(tokenizer.encode(prompt))
    completion_tokens = len(tokenizer.encode(answer))
    return {
        "id": "chatcmpl-" + uuid.uuid4().hex,
        "object": "chat.completion",
        "created": int(time.time()),
        "model": MODEL_ID,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": answer},
                     "finish_reason": "stop"}],
        "usage": {"prompt_tokens": prompt_tokens,
                  "completion_tokens": completion_tokens,
                  "total_tokens": prompt_tokens + completion_tokens},
        "x_nova_elapsed_seconds": round(time.time() - started, 3),
        "x_nova_checkpoint_sha256": checkpoint_sha256,
    }
