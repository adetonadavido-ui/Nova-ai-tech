"""Validate a trusted local NOVA checkpoint against its tokenizer and architecture.

Checkpoint files are Python/PyTorch serialization. Only validate artifacts produced
by NOVA or from another source whose provenance you explicitly trust.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch

from nova_transformer import NOVATransformer, NOVATransformerConfig
from nova_tokenizer import NOVATokenizer
from nova_bpe_tokenizer import NOVABPETokenizer


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate(checkpoint_path: Path, tokenizer_path: Path) -> dict:
    checkpoint_path = Path(checkpoint_path)
    tokenizer_path = Path(tokenizer_path)
    if not checkpoint_path.is_file():
        raise ValueError(f"Checkpoint does not exist: {checkpoint_path}")
    if not tokenizer_path.is_file():
        raise ValueError(f"Tokenizer does not exist: {tokenizer_path}")

    # weights_only=False is required by current NOVA checkpoints because they
    # include optimizer and RNG state. Never run this on untrusted checkpoint files.
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if not isinstance(state, dict):
        raise ValueError("Checkpoint root must be a dictionary.")
    required = {"config", "model_state_dict", "training_args"}
    missing = sorted(required - state.keys())
    if missing:
        raise ValueError(f"Checkpoint is missing required fields: {missing}")

    config_data = state["config"]
    if not isinstance(config_data, dict):
        raise ValueError("Checkpoint config must be a dictionary.")
    config = NOVATransformerConfig(**config_data)
    if min(config.vocab_size, config.context_length, config.width,
           config.layers, config.heads) < 1:
        raise ValueError("Checkpoint model dimensions must all be positive.")
    if config.width % config.heads:
        raise ValueError("Checkpoint width must be divisible by attention heads.")

    metadata = json.loads(tokenizer_path.read_text(encoding="utf-8"))
    if not isinstance(metadata, dict):
        raise ValueError("Tokenizer metadata root must be a dictionary.")
    fmt = metadata.get("format")
    if fmt == "nova-byte-bpe-v1":
        tokenizer = NOVABPETokenizer.from_file(tokenizer_path)
        tokenizer_type = "bpe"
    elif fmt == "nova-word-v1":
        vocab = metadata.get("vocab")
        if not isinstance(vocab, dict):
            raise ValueError("Word tokenizer vocab must be a dictionary.")
        required_tokens = ("<|pad|>", "<|bos|>", "<|eos|>", "<|unk|>",
                           "<|system|>", "<|user|>", "<|assistant|>")
        missing_tokens = [token for token in required_tokens if token not in vocab]
        if missing_tokens:
            raise ValueError(f"Word tokenizer is missing required tokens: {missing_tokens}.")
        try:
            token_ids = [int(value) for value in vocab.values()]
        except (TypeError, ValueError) as error:
            raise ValueError("Word tokenizer vocabulary IDs must be integers.") from error
        if len(set(token_ids)) != len(token_ids) or sorted(token_ids) != list(range(len(vocab))):
            raise ValueError("Word tokenizer vocabulary IDs must be unique and contiguous from zero.")
        tokenizer = NOVATokenizer.from_file(tokenizer_path)
        tokenizer_type = "word"
    else:
        raise ValueError(f"Unsupported tokenizer format: {fmt!r}")

    training_args = state["training_args"]
    if not isinstance(training_args, dict):
        raise ValueError("Checkpoint training_args must be a dictionary.")
    recorded_type = training_args.get("tokenizer_type", "word")
    if recorded_type != tokenizer_type:
        raise ValueError(
            f"Tokenizer type mismatch: checkpoint says {recorded_type!r}, "
            f"tokenizer file is {tokenizer_type!r}."
        )
    if tokenizer.get_vocab_size() != config.vocab_size:
        raise ValueError(
            f"Vocabulary mismatch: checkpoint expects {config.vocab_size}, "
            f"tokenizer contains {tokenizer.get_vocab_size()}."
        )
    for token in ("<|bos|>", "<|eos|>", "<|pad|>"):
        if tokenizer.token_to_id(token) is None:
            raise ValueError(f"Tokenizer is missing required token {token}.")

    model = NOVATransformer(config)
    try:
        model.load_state_dict(state["model_state_dict"], strict=True)
    except (RuntimeError, TypeError) as error:
        raise ValueError(f"Model weights do not match the declared architecture: {error}") from error

    return {
        "status": "compatible",
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": sha256(checkpoint_path),
        "tokenizer": str(tokenizer_path),
        "tokenizer_sha256": sha256(tokenizer_path),
        "tokenizer_type": tokenizer_type,
        "tokenizer_format": fmt,
        "vocabulary_size": tokenizer.get_vocab_size(),
        "architecture": config.to_dict(),
        "parameter_count": model.parameter_count(),
        "warning": "Compatibility and file integrity do not establish model quality, factuality, safety, or production readiness.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate a trusted NOVA checkpoint/tokenizer pair.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    tokenizer_path = args.tokenizer or (args.checkpoint.parent / "tokenizer.json")
    report = validate(args.checkpoint, tokenizer_path)
    rendered = json.dumps(report, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")


if __name__ == "__main__":
    main()
