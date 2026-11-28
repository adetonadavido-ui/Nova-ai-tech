"""Inspect first-token generation behaviour for NOVA checkpoints.

This diagnostic does not alter logits or improve model quality. It records whether
EOS dominates before generation, and what ordinary tokens compete with it.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch

from nova_bpe_tokenizer import NOVABPETokenizer
from nova_tokenizer import NOVATokenizer
from nova_transformer import NOVATransformer, NOVATransformerConfig

PROMPTS = [
    "Explain what a variable is in programming.",
    "What is 2 + 2? Answer briefly.",
    "Why do plants need sunlight?",
    "Explain the difference between a fact and an opinion.",
    "Give a simple step-by-step method for debugging a program.",
    "What should an AI assistant do when it is unsure?",
]
CONTROL_TOKENS = ("<|pad|>", "<|bos|>", "<|unk|>", "<|system|>", "<|user|>", "<|assistant|>")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def token_record(tokenizer, token_id: int, probability: float) -> dict:
    return {
        "id": int(token_id),
        "decoded": tokenizer.decode([int(token_id)])[:80],
        "probability": round(float(probability), 8),
    }


@torch.inference_mode()
def diagnose(model, tokenizer, config, prompt: str, device: torch.device, top_k: int = 5) -> dict:
    serialized = f"<|user|>\n{prompt.strip()}\n<|assistant|>\n"
    encoded = [tokenizer.token_to_id("<|bos|>"), *tokenizer.encode(serialized)]
    original_length = len(encoded)
    encoded = encoded[-config.context_length:]
    input_ids = torch.tensor([encoded], dtype=torch.long, device=device)
    logits = model(input_ids)[:, -1, :].float()[0]
    probabilities = torch.softmax(logits, dim=-1)

    eos_id = tokenizer.token_to_id("<|eos|>")
    blocked = {
        token_id for token_id in
        (tokenizer.token_to_id(token) for token in CONTROL_TOKENS)
        if token_id is not None and token_id != eos_id
    }
    eligible_logits = logits.clone()
    if blocked:
        eligible_logits[list(blocked)] = float("-inf")
    eligible_probabilities = torch.softmax(eligible_logits, dim=-1)

    raw_order = torch.argsort(logits, descending=True)
    eligible_order = torch.argsort(eligible_logits, descending=True)
    eos_logit = float(logits[eos_id]) if eos_id is not None else None
    eos_rank = int((raw_order == eos_id).nonzero(as_tuple=True)[0][0]) + 1 if eos_id is not None else None
    eligible_eos_rank = int((eligible_order == eos_id).nonzero(as_tuple=True)[0][0]) + 1 if eos_id is not None else None

    return {
        "prompt": prompt,
        "prompt_tokens_before_truncation": original_length,
        "prompt_tokens_used": len(encoded),
        "context_length": config.context_length,
        "prompt_was_truncated": original_length > config.context_length,
        "eos": {
            "token_id": eos_id,
            "logit": round(eos_logit, 6) if eos_logit is not None else None,
            "raw_probability": round(float(probabilities[eos_id]), 8) if eos_id is not None else None,
            "raw_rank": eos_rank,
            "rank_after_blocking_control_tokens": eligible_eos_rank,
        },
        "top_raw_tokens": [
            token_record(tokenizer, int(idx), probabilities[int(idx)])
            for idx in raw_order[:top_k]
        ],
        "top_eligible_tokens": [
            token_record(tokenizer, int(idx), eligible_probabilities[int(idx)])
            for idx in eligible_order[:top_k]
        ],
    }


def load_pair(checkpoint_path: Path, tokenizer_path: Path, device: torch.device):
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    config = NOVATransformerConfig(**state["config"])
    meta = json.loads(tokenizer_path.read_text(encoding="utf-8"))
    if meta.get("format") == "nova-byte-bpe-v1":
        tokenizer = NOVABPETokenizer.from_file(tokenizer_path)
    elif meta.get("format") == "nova-word-v1":
        tokenizer = NOVATokenizer.from_file(tokenizer_path)
    else:
        raise SystemExit("Unsupported tokenizer format")
    if tokenizer.get_vocab_size() != config.vocab_size:
        raise SystemExit(f"Vocabulary mismatch for {checkpoint_path}")
    model = NOVATransformer(config)
    model.load_state_dict(state["model_state_dict"], strict=True)
    model.to(device).eval()
    return model, tokenizer, config


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    device = torch.device("cpu")
    result = {
        "purpose": "First-token diagnostic only; it is not a model-quality score.",
        "baseline_sha256": sha256(args.baseline),
        "candidate_sha256": sha256(args.candidate),
        "tokenizer_sha256": sha256(args.tokenizer),
        "checkpoints": {},
    }
    for label, path in (("pretraining_baseline", args.baseline), ("sft_candidate", args.candidate)):
        model, tokenizer, config = load_pair(path, args.tokenizer, device)
        result["checkpoints"][label] = {
            "checkpoint": str(path),
            "context_length": config.context_length,
            "prompts": [diagnose(model, tokenizer, config, prompt, device) for prompt in PROMPTS],
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({
        "output": str(args.output),
        "prompts_per_checkpoint": len(PROMPTS),
        "baseline_sha256": result["baseline_sha256"],
        "candidate_sha256": result["candidate_sha256"],
        "note": result["purpose"],
    }, indent=2))


if __name__ == "__main__":
    main()
