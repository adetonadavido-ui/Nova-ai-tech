"""Run identical prompts against pre-SFT and SFT NOVA checkpoints."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import torch

from evaluate_nova import generate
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


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_model(checkpoint_path, tokenizer_path):
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    config = NOVATransformerConfig(**state["config"])
    metadata = json.loads(tokenizer_path.read_text(encoding="utf-8"))
    if metadata.get("format") == "nova-byte-bpe-v1":
        tokenizer = NOVABPETokenizer.from_file(tokenizer_path)
    elif metadata.get("format") == "nova-word-v1":
        tokenizer = NOVATokenizer.from_file(tokenizer_path)
    else:
        raise ValueError("Unsupported tokenizer format.")
    if tokenizer.get_vocab_size() != config.vocab_size:
        raise ValueError(f"Tokenizer mismatch for {checkpoint_path}.")
    model = NOVATransformer(config)
    model.load_state_dict(state["model_state_dict"], strict=True)
    return model.eval(), tokenizer, config


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    baseline, tokenizer, config = load_model(args.baseline, args.tokenizer)
    candidate, candidate_tokenizer, candidate_config = load_model(args.candidate, args.tokenizer)
    if candidate_config.to_dict() != config.to_dict():
        raise SystemExit("Checkpoint architectures differ; comparison is not controlled.")
    if candidate_tokenizer.get_vocab_size() != tokenizer.get_vocab_size():
        raise SystemExit("Checkpoint tokenizers differ.")

    rows = []
    for index, prompt in enumerate(PROMPTS, 1):
        messages = [{"role": "user", "content": prompt}]
        before = generate(baseline, tokenizer, config, messages, 64, torch.device("cpu"))
        after = generate(candidate, candidate_tokenizer, candidate_config, messages, 64, torch.device("cpu"))
        rows.append({
            "id": f"paired-{index}",
            "prompt": prompt,
            "baseline_pre_sft": before,
            "candidate_post_sft": after,
            "baseline_characters": len(before),
            "candidate_characters": len(after),
            "baseline_nonempty": bool(before.strip()),
            "candidate_nonempty": bool(after.strip()),
        })

    report = {
        "status": "paired_inference_comparison_completed",
        "method": "same tokenizer, architecture, prompts, max generation length and greedy decoding",
        "baseline_checkpoint_sha256": sha256(args.baseline),
        "candidate_checkpoint_sha256": sha256(args.candidate),
        "prompt_count": len(rows),
        "baseline_nonempty_count": sum(row["baseline_nonempty"] for row in rows),
        "candidate_nonempty_count": sum(row["candidate_nonempty"] for row in rows),
        "warning": "Output length and non-emptiness are operational diagnostics, not measures of correctness or reasoning. Human review remains required.",
        "results": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
