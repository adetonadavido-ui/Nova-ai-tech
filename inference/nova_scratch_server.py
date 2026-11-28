"""OpenAI-compatible inference server for NOVA-Scratch checkpoints.

This serves only a NOVA-owned checkpoint produced by pretrain_from_scratch.py.
It is a minimal non-streaming research server, not a high-throughput engine.
"""
from __future__ import annotations
import json, os, secrets, time, uuid
from pathlib import Path
from typing import Any
import torch
from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel, Field
from training.nova_tokenizer import NOVATokenizer
from training.nova_bpe_tokenizer import NOVABPETokenizer
from training.nova_transformer import NOVATransformer, NOVATransformerConfig

CHECKPOINT_DIR = Path(os.getenv("NOVA_CHECKPOINT_DIR", "/models/nova-scratch"))
API_KEY = os.getenv("NOVA_INFERENCE_API_KEY", "")
MODEL_ID = os.getenv("NOVA_MODEL_ID", "nova-scratch")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
app = FastAPI(title="NOVA Scratch Inference", version="0.1.1")
model = None
tokenizer = None
config = None
eos_id = None

@app.on_event("startup")
def load_checkpoint():
    global model, tokenizer, config, eos_id
    if not API_KEY:
        raise RuntimeError("NOVA_INFERENCE_API_KEY must be configured.")
    checkpoint_path = CHECKPOINT_DIR / "best.pt"
    tokenizer_path = CHECKPOINT_DIR / "tokenizer.json"
    if not checkpoint_path.is_file() or not tokenizer_path.is_file():
        raise RuntimeError("Checkpoint best.pt and tokenizer.json are required.")
    # Checkpoints contain Python/NumPy RNG states. Only load checkpoints produced
    # by this project from a trusted local source.
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    config = NOVATransformerConfig(**state["config"])
    model = NOVATransformer(config)
    model.load_state_dict(state["model_state_dict"])
    model.to(DEVICE).eval()
    tokenizer_data = json.loads(tokenizer_path.read_text(encoding="utf-8"))
    if tokenizer_data.get("format") == "nova-byte-bpe-v1":
        tokenizer = NOVABPETokenizer.from_file(tokenizer_path)
    elif tokenizer_data.get("format") == "nova-word-v1":
        tokenizer = NOVATokenizer.from_file(tokenizer_path)
    else:
        raise RuntimeError("Unsupported NOVA tokenizer format.")
    if tokenizer.get_vocab_size() != config.vocab_size:
        raise RuntimeError("Checkpoint vocabulary size does not match tokenizer.")
    checkpoint_tokenizer_type = state.get("training_args", {}).get("tokenizer_type", "word")
    loaded_tokenizer_type = "bpe" if tokenizer_data.get("format") == "nova-byte-bpe-v1" else "word"
    if checkpoint_tokenizer_type != loaded_tokenizer_type:
        raise RuntimeError(
            "Checkpoint tokenizer type does not match tokenizer.json; restore the matching tokenizer."
        )
    eos_id = tokenizer.token_to_id("<|eos|>")

def require_auth(authorization: str | None):
    supplied = authorization.removeprefix("Bearer ").strip() if authorization else ""
    if not secrets.compare_digest(supplied, API_KEY):
        raise HTTPException(status_code=401, detail="Invalid bearer token.")

@app.get("/health")
def health():
    return {"status": "ok" if model is not None else "loading", "model": MODEL_ID, "device": DEVICE.type}

@app.get("/v1/models")
def models(authorization: str | None = Header(default=None)):
    require_auth(authorization)
    return {"object": "list", "data": [{"id": MODEL_ID, "object": "model", "owned_by": "novatech"}]}

class Message(BaseModel):
    role: str = Field(pattern="^(system|user|assistant)$")
    content: str = Field(min_length=1, max_length=12000)

class ChatRequest(BaseModel):
    model: str
    messages: list[Message] = Field(min_length=1, max_length=32)
    max_tokens: int = Field(default=128, ge=1, le=512)
    temperature: float = Field(default=0.8, ge=0.0, le=2.0)
    top_p: float = Field(default=0.9, gt=0.0, le=1.0)

def make_prompt(messages: list[Message]) -> str:
    parts = []
    for item in messages:
        parts.append(f"<|{item.role}|>\n{item.content.strip()}\n")
    parts.append("<|assistant|>\n")
    return "\n".join(parts)

@torch.inference_mode()
def generate(prompt: str, max_tokens: int, temperature: float, top_p: float) -> str:
    ids = [tokenizer.token_to_id("<|bos|>"), *tokenizer.encode(prompt)]
    ids = ids[-config.context_length:]
    input_ids = torch.tensor([ids], dtype=torch.long, device=DEVICE)
    output = []
    for _ in range(max_tokens):
        context = input_ids[:, -config.context_length:]
        logits = model(context)[:, -1, :].float()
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
    answer = generate(prompt, payload.max_tokens, payload.temperature, payload.top_p)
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
    }
